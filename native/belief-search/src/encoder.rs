//! Borrow the pinned native Hartford codec's sparse buffers until the scoring
//! call returns. There is no process boundary or numerical serialization.
use crate::Result;
use std::{
    ffi::{CStr, c_char, c_void},
    marker::PhantomData,
    ptr::NonNull,
    slice,
};

#[repr(C)]
struct View {
    data: *const c_void,
    length: usize,
    rows: usize,
    cols: usize,
    dtype: u32,
    key: u32,
}

#[link(name = "patchwork_replay_converter")]
unsafe extern "C" {
    fn pn_version() -> u32;
    fn pn_configure(data: *const u8, len: usize) -> *mut c_void;
    fn pn_encode_direct(
        c: *const c_void,
        data: *const u8,
        len: usize,
        request: *const u8,
        request_len: usize,
    ) -> *mut c_void;
    fn pn_error() -> *const c_char;
    fn pn_views(output: *const c_void, len: *mut usize) -> *const View;
    fn pn_free(output: *mut c_void);
    fn pn_context_free(context: *mut c_void);
}

fn error() -> String {
    // The codec's last error is a thread-local nul-terminated buffer.
    unsafe { CStr::from_ptr(pn_error()).to_string_lossy().into_owned() }
}

pub struct Encoder(NonNull<c_void>);
// The ABI's Context contains only frozen dictionaries. Encoding borrows it
// immutably, allocates a private Output and uses a thread-local error slot.
unsafe impl Sync for Encoder {}
unsafe impl Send for Encoder {}
impl Drop for Encoder {
    fn drop(&mut self) {
        unsafe { pn_context_free(self.0.as_ptr()) }
    }
}

impl Encoder {
    pub fn new(config: &[u8]) -> Result<Self> {
        if unsafe { pn_version() } != 1 {
            return Err("wrong encoder ABI".into());
        }
        let ptr = unsafe { pn_configure(config.as_ptr(), config.len()) };
        Ok(Self(NonNull::new(ptr).ok_or_else(error)?))
    }

    pub fn encode(&self, obs: &[u8], req: &[u8]) -> Result<Record<'_>> {
        // Both slices stay alive until the encoder returns. Output buffers
        // have independent ownership and never borrow these JSON strings.
        let raw = unsafe {
            pn_encode_direct(
                self.0.as_ptr(),
                obs.as_ptr(),
                obs.len(),
                req.as_ptr(),
                req.len(),
            )
        };
        let mut record = Borrowed {
            owner: NonNull::new(raw).ok_or_else(error)?,
            buffers: [None; 19],
            context: PhantomData,
        };
        let mut len = 0;
        let views = unsafe { pn_views(record.owner.as_ptr(), &mut len) };
        if views.is_null() || len != 19 {
            return Err("incompatible sparse layout".into());
        }
        for view in unsafe { slice::from_raw_parts(views, len) } {
            let v = record
                .buffers
                .get_mut(view.key as usize)
                .ok_or("bad encoder key")?;
            if v.is_some()
                || view.length
                    != view
                        .rows
                        .checked_mul(view.cols.max(1))
                        .ok_or("shape overflow")?
                || view.data.is_null()
                || view.dtype > 2
                || view.length > isize::MAX as usize / 8
            {
                return Err("invalid encoder buffer".into());
            }
            *v = Some((view.data, view.length, view.dtype));
        }
        Ok(Record::Reference(Box::new(record)))
    }
}

type Buffer = (*const c_void, usize, u32);
pub struct Borrowed<'a> {
    owner: NonNull<c_void>,
    buffers: [Option<Buffer>; 19],
    context: PhantomData<&'a Encoder>,
}
impl Drop for Borrowed<'_> {
    fn drop(&mut self) {
        unsafe { pn_free(self.owner.as_ptr()) }
    }
}
impl Borrowed<'_> {
    fn get<T>(&self, k: usize, t: u32) -> &[T] {
        let (p, n, d) = self.buffers[k].unwrap();
        assert_eq!(d, t);
        if n == 0 {
            return &[];
        }
        assert!(p.cast::<T>().is_aligned());
        // Only the two typed accessors below use this helper. Buffer storage
        // belongs to owner, whose Drop cannot run while this borrow is live.
        unsafe { slice::from_raw_parts(p.cast::<T>(), n) }
    }
    pub fn f(&self, k: usize) -> &[f32] {
        self.get(k, 1)
    }
    pub fn i(&self, k: usize) -> &[i32] {
        self.get(k, 0)
    }
}

pub enum Record<'a> {
    Reference(Box<Borrowed<'a>>),
    Direct(Box<crate::direct::Graph>),
}
impl Record<'_> {
    #[inline]
    pub fn i(&self, k: usize) -> &[i32] {
        match self {
            Self::Reference(r) => r.i(k),
            Self::Direct(r) => &r.ints[k],
        }
    }
    #[inline]
    pub fn f(&self, k: usize) -> &[f32] {
        match self {
            Self::Reference(r) => r.f(k),
            Self::Direct(r) => &r.floats[if k == 12 { 3 } else { k / 3 }],
        }
    }
}
