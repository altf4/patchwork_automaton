//! One result per independently compressed frame. No filenames from a
//! worker are ever used for I/O. Both the relay and the trainer check the
//! digest and the binding to the immutable job and global game index.
use serde_json::Value;
use std::io::{Read, Write};

type Result<T> = std::result::Result<T, String>;
const MAX: usize = 64 << 20;

#[link(name = "libzstd.so.1", kind = "dylib", modifiers = "+verbatim")]
unsafe extern "C" {
    fn ZSTD_compressBound(n: usize) -> usize;
    fn ZSTD_compress(dst: *mut u8, n: usize, src: *const u8, len: usize, level: i32) -> usize;
    fn ZSTD_decompress(dst: *mut u8, n: usize, src: *const u8, len: usize) -> usize;
    fn ZSTD_isError(code: usize) -> u32;
}
#[link(name = "libcrypto.so.3", kind = "dylib", modifiers = "+verbatim")]
unsafe extern "C" {
    fn SHA256(p: *const u8, n: usize, out: *mut u8) -> *mut u8;
}
pub fn sha(data: &[u8]) -> [u8; 32] {
    let mut out = [0; 32];
    // All FFI calls use owned, live slices and their actual byte lengths.
    assert!(!unsafe { SHA256(data.as_ptr(), data.len(), out.as_mut_ptr()) }.is_null());
    out
}
pub fn hex(b: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(2 * b.len());
    for c in b {
        write!(s, "{c:02x}").unwrap();
    }
    s
}
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
pub fn compress(raw: &[u8], level: i32) -> Result<Vec<u8>> {
    let mut out = vec![0; unsafe { ZSTD_compressBound(raw.len()) }];
    let n = unsafe { ZSTD_compress(out.as_mut_ptr(), out.len(), raw.as_ptr(), raw.len(), level) };
    if unsafe { ZSTD_isError(n) } != 0 {
        return Err("compression failed".into());
    }
    out.truncate(n);
    Ok(out)
}
pub fn decompress(bytes: &[u8], n: usize) -> Result<Vec<u8>> {
    let mut out = vec![0; n];
    let len = unsafe { ZSTD_decompress(out.as_mut_ptr(), n, bytes.as_ptr(), bytes.len()) };
    if len != n || unsafe { ZSTD_isError(len) } != 0 {
        return Err("bad compressed length".into());
    }
    Ok(out)
}

pub struct Frame {
    pub hash: [u8; 32],
    pub data: Vec<u8>,
    raw_size: usize,
}
impl Frame {
    pub fn pack(meta: &Value, tapes: &[Vec<u8>]) -> Result<Self> {
        let mut raw = serde_json::to_vec(meta).map_err(err)?;
        raw.push(b'\n');
        for bytes in tapes {
            raw.extend_from_slice(bytes);
        }
        if raw.len() > MAX {
            return Err("oversize game record".into());
        }
        let data = compress(&raw, 2)?;
        Ok(Self {
            hash: sha(&data),
            data,
            raw_size: raw.len(),
        })
    }
    pub fn send(&self, mut w: impl Write) -> Result<()> {
        w.write_all(&(self.data.len() as u32).to_le_bytes())
            .map_err(err)?;
        w.write_all(&(self.raw_size as u32).to_le_bytes())
            .map_err(err)?;
        w.write_all(&self.hash).map_err(err)?;
        w.write_all(&self.data).map_err(err)?;
        w.flush().map_err(err)
    }
    pub fn read(mut r: impl Read) -> Result<Self> {
        let mut header = [0u8; 40];
        r.read_exact(&mut header).map_err(err)?;
        let n = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
        let raw_size = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
        if !(1..=MAX).contains(&raw_size) || !(1..=MAX + 1048576).contains(&n) {
            return Err("invalid frame size".into());
        }
        let mut data = vec![0; n];
        r.read_exact(&mut data).map_err(err)?;
        let hash = sha(&data);
        if header[8..] != hash {
            return Err("frame checksum mismatch".into());
        }
        Ok(Self {
            hash,
            data,
            raw_size,
        })
    }
    pub fn unpack(&self, job: &str) -> Result<(usize, Value, Vec<Vec<u8>>)> {
        let raw = decompress(&self.data, self.raw_size)?;
        let pos = raw
            .iter()
            .position(|x| *x == b'\n')
            .ok_or("missing header")?;
        let mut meta: Value = serde_json::from_slice(&raw[..pos]).map_err(err)?;
        if meta["job"] != job {
            return Err("result for another job".into());
        }
        let i = meta["index"].as_u64().ok_or("missing game index")? as usize;
        let row = meta["game"].take();
        if row["index"] != i || row.get("path").is_some() {
            return Err("bad game identity or remote pathname".into());
        }
        let mut start = pos + 1;
        let mut tapes = vec![];
        if row.get("reward").is_some() {
            if !matches!(row["reward"].as_i64(), Some(-1..=1)) || row.get("error").is_some() {
                return Err("bad reward".into());
            }
            for ext in ["ppo", "belief", "leaf"] {
                let len = row["sizes"][ext].as_u64().ok_or("no tape size")? as usize;
                if len == 0 || len > raw.len() - start {
                    return Err("invalid tape length".into());
                }
                tapes.push(raw[start..start + len].to_vec());
                start += len;
            }
            if row["bytes"] != start - pos - 1 {
                return Err("tape size mismatch".into());
            }
        }
        if start != raw.len() {
            return Err("trailing game data".into());
        }
        Ok((i, row, tapes))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn framing() {
        assert_eq!(
            hex(&sha(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let tapes = vec![vec![1, 2], vec![3], vec![4, 5, 6]];
        let row = json!({"index":17,"reward":1,"sizes":{"ppo":2,"belief":1,"leaf":3},"bytes":6});
        let f = Frame::pack(&json!({"index":17,"job":"j","game":row}), &tapes).unwrap();
        let mut bytes = vec![];
        f.send(&mut bytes).unwrap();
        assert_eq!(
            Frame::read(&bytes[..]).unwrap().unpack("j").unwrap(),
            (17, row, tapes)
        );
        assert!(f.unpack("other").is_err());
        assert!(Frame::read(&bytes[..bytes.len() - 1]).is_err());
        bytes[41] ^= 1;
        assert!(Frame::read(&bytes[..]).is_err());
        assert!(Frame::read(&[255u8; 40][..]).is_err());
    }
    #[test]
    fn reject_bad_receipt() {
        for r in [
            json!({"index":1,"path":".."}),
            json!({"index":1,"reward":1,"sizes":{"ppo":18446744073709551615u64}}),
            json!({"index":2}),
        ] {
            assert!(
                Frame::pack(&json!({"index":1,"job":"j","game":r}), &[])
                    .unwrap()
                    .unpack("j")
                    .is_err()
            );
        }
    }
}
