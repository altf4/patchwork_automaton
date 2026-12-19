//! Owned numerical-array ABI. Only input views cross the JSON boundary; dense
//! matrices, CSR construction and role interning never execute in Python.
use crate::{features::Record, live, make_lookups};
use serde_json::Value;
use std::{
    cell::RefCell,
    ffi::{CString, c_char, c_void},
    panic::{AssertUnwindSafe, catch_unwind},
};

thread_local! {static ERROR:RefCell<CString>=RefCell::new(CString::new("").unwrap());}
fn error(e: impl ToString) {
    ERROR.with(|x| *x.borrow_mut() = CString::new(e.to_string().replace('\0', " ")).unwrap());
}
fn guard<T: Default>(f: impl FnOnce() -> anyhow::Result<T>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => {
            error(e);
            T::default()
        }
        Err(_) => {
            error("Native encoder panic");
            T::default()
        }
    }
}
#[repr(C)]
pub struct View {
    data: *const c_void,
    length: usize,
    rows: usize,
    cols: usize,
    dtype: u32,
    key: u32,
}
enum Buffer {
    Int(Vec<i32>),
    Float(Vec<f32>),
    Long(Vec<i64>),
}
pub struct Output {
    buffers: Vec<Buffer>,
    views: Vec<View>,
}
impl Output {
    fn push(&mut self, key: u32, buffer: Buffer, rows: usize, cols: usize) {
        let (data, length, dtype) = match &buffer {
            Buffer::Int(v) => (v.as_ptr().cast(), v.len(), 0),
            Buffer::Float(v) => (v.as_ptr().cast(), v.len(), 1),
            Buffer::Long(v) => (v.as_ptr().cast(), v.len(), 2),
        };
        self.buffers.push(buffer);
        self.views.push(View {
            data,
            length,
            rows,
            cols,
            dtype,
            key,
        });
    }
    fn from(r: Record) -> Self {
        let mut out = Self {
            buffers: Vec::new(),
            views: Vec::new(),
        };
        for (i, rows) in [&r.nodes, &r.local, &r.context].into_iter().enumerate() {
            let mut splits = vec![0];
            let mut columns = Vec::new();
            let mut values = Vec::new();
            for row in rows {
                for (c, v) in row {
                    columns.push(*c as i32);
                    values.push(*v);
                }
                splits.push(columns.len() as i32);
            }
            let n = splits.len();
            let m = columns.len();
            out.push((i * 3) as u32, Buffer::Int(splits), n, 0);
            out.push((i * 3 + 1) as u32, Buffer::Int(columns), m, 0);
            out.push((i * 3 + 2) as u32, Buffer::Float(values), m, 0);
        }
        let n = r.roles.len();
        out.push(
            9,
            Buffer::Int(r.roles.into_iter().flatten().collect()),
            n,
            3,
        );
        let n = r.edges.len();
        out.push(
            10,
            Buffer::Int(r.edges.into_iter().flatten().collect()),
            n,
            3,
        );
        let n = r.refs.len();
        out.push(
            11,
            Buffer::Int(r.refs.into_iter().flatten().collect()),
            n,
            2,
        );
        let n = r.ref_values.len();
        out.push(12, Buffer::Float(r.ref_values), n, 0);
        let n = r.identity_ids.len();
        out.push(13, Buffer::Int(r.identity_ids), n, 0);
        let n = r.identity_base_nodes.len();
        out.push(14, Buffer::Int(r.identity_base_nodes), n, 0);
        let n = r.identity_roles.len();
        out.push(
            15,
            Buffer::Int(r.identity_roles.into_iter().flatten().collect()),
            n,
            3,
        );
        let n = r.source_group.len();
        out.push(16, Buffer::Long(r.source_group), n, 0);
        let n = r.source_unique.len();
        out.push(17, Buffer::Long(r.source_unique), n, 0);
        out.push(
            18,
            Buffer::Int(vec![
                r.board_nodes as i32,
                r.action,
                r.kind,
                r.identity_context,
            ]),
            4,
            0,
        );
        out
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn pn_version() -> u32 {
    1
}
#[unsafe(no_mangle)]
pub extern "C" fn pn_error() -> *const c_char {
    ERROR.with(|e| e.borrow().as_ptr())
}
pub struct Context {
    config: Value,
    lookup: crate::Lookups,
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pn_configure(data: *const u8, len: usize) -> *mut Context {
    guard(|| {
        anyhow::ensure!(!data.is_null(), "Null encoder configuration");
        let mut v: Value =
            serde_json::from_slice(unsafe { std::slice::from_raw_parts(data, len) })?;
        anyhow::ensure!(
            v["encoder"]["representation"] == "arena-hartford-sparse-v4",
            "Wrong feature contract"
        );
        let mut lookup = make_lookups(&v);
        // Shared Python code already normalized live action semantics. Keep
        // compact f32 descriptors, not duplicate JSON trees in every worker.
        lookup.semantics.clear();
        lookup.abilities.clear();
        for key in [
            "traits",
            "encoder",
            "ability_keys",
            "modes",
            "runtime_abilities",
            "verified_abilities",
            "intrinsic_sources",
            "keyword_groups",
            "fixed_productions",
        ] {
            v.as_object_mut().unwrap().remove(key);
        }
        Ok(Box::into_raw(Box::new(Context { config: v, lookup })))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pn_encode(
    context: *const Context,
    data: *const u8,
    len: usize,
) -> *mut Output {
    guard(|| {
        anyhow::ensure!(!data.is_null(), "Null private observation");
        let context =
            unsafe { context.as_ref() }.ok_or_else(|| anyhow::anyhow!("Null encoder context"))?;
        let v: Value = serde_json::from_slice(unsafe { std::slice::from_raw_parts(data, len) })?;
        Ok(Box::into_raw(Box::new(Output::from(live::encode(
            v,
            &context.config,
            &context.lookup,
        )?))))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pn_views(output: *const Output, len: *mut usize) -> *const View {
    guard(|| {
        let out = unsafe { output.as_ref() }.ok_or_else(|| anyhow::anyhow!("Null arrays"))?;
        let len = unsafe { len.as_mut() }.ok_or_else(|| anyhow::anyhow!("Null count"))?;
        *len = out.views.len();
        Ok(out.views.as_ptr())
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pn_free(output: *mut Output) {
    if !output.is_null() {
        drop(unsafe { Box::from_raw(output) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pn_context_free(context: *mut Context) {
    if !context.is_null() {
        drop(unsafe { Box::from_raw(context) });
    }
}
