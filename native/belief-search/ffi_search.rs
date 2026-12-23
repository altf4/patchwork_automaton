//! Optional belief search extension. ABI 1 returns owned, disjoint handles.
use super::*;
use rustmage_core::engine::{Completion, Game, SearchPosition};

/// # Safety
/// Read a live, exclusively held session. The output array holds two u32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rm_search_shuffles(handle: *const Session, out: *mut u32) -> bool {
    if handle.is_null() || out.is_null() {
        return false;
    }
    unsafe {
        let counts = (*handle).search_shuffles();
        std::ptr::copy_nonoverlapping(counts.as_ptr(), out, 2);
    }
    true
}

#[unsafe(no_mangle)]
pub extern "C" fn rm_search_disguises() -> *mut c_char {
    catch_unwind(|| output(serde_json::to_string(&Game::search_disguises()).expect("static cards")))
        .unwrap_or(std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub extern "C" fn rm_search_version() -> u32 {
    1
}

unsafe fn build<T>(error: *mut *mut c_char, f: impl FnOnce() -> Result<T, String>) -> *mut T {
    if error.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        *error = std::ptr::null_mut();
    }
    let result = catch_unwind(AssertUnwindSafe(f));
    let message = match result {
        Ok(Ok(value)) => return Box::into_raw(Box::new(value)),
        Ok(Err(e)) => e,
        Err(_) => "hypothesis construction panic".into(),
    };
    unsafe {
        *error = output(message);
    }
    std::ptr::null_mut()
}

/// # Safety
/// Handle must be an exclusively held live session. Error must be writable.
/// The returned position does not borrow the session. Use rm_search_free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rm_search_position(
    handle: *const Session,
    viewer: u32,
    revision: u64,
    error: *mut *mut c_char,
) -> *mut SearchPosition {
    unsafe {
        build(error, || {
            let session = handle.as_ref().ok_or("null session")?;
            session.search_position(playback_player(viewer)?, revision)
        })
    }
}

/// Return the viewer's exile slots as JSON. Supply one [marker, card]
/// pair in Completion.exiled for each slot whose visible field is null.
///
/// # Safety
/// The position must be live. Release the output with rm_string_free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rm_search_exiles(position: *const SearchPosition) -> *mut c_char {
    catch_unwind(|| {
        let position = unsafe { position.as_ref() }?;
        Some(output(serde_json::to_string(position.exiles()).ok()?))
    })
    .ok()
    .flatten()
    .unwrap_or(std::ptr::null_mut())
}

/// # Safety
/// Position must be live, completion a NUL-terminated JSON string and error
/// writable. Use the normal rm_free for the new Session and rm_string_free
/// for non-null errors. No live-game handle is accepted here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rm_search_game(
    position: *const SearchPosition,
    input: *const c_char,
    error: *mut *mut c_char,
) -> *mut Session {
    unsafe {
        build(error, || {
            let position = position.as_ref().ok_or("null search position")?;
            if input.is_null() {
                return Err("null completion".into());
            }
            let c: Completion = serde_json::from_slice(CStr::from_ptr(input).to_bytes())
                .map_err(|_| "invalid completion or unknown card")?;
            Ok(Session::from_game(Game::from_hypothesis(position, c)?))
        })
    }
}

/// # Safety
/// Release exactly once after all reads have finished. Null is allowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rm_search_free(position: *mut SearchPosition) {
    if !position.is_null() {
        drop(unsafe { Box::from_raw(position) });
    }
}
