//! One BSPPO001 file per completed game. This sink is owned by the real
//! match driver and never by a pilot, planner or simulated line. Drop the
//! entire sink if the game fails. All numeric fields are little endian.
//!
//! Header: magic[8], seat-zero reward i32, decision count u32.
//! Decision: seat u32, flags u32, revision u64, byte-counted audit JSON,
//! factor count u32, factors in sampling order.
//! Factor: chosen u32, option count u32, f64 probabilities, 19 arrays
//! in v6 order (each a u32 length then that many i32 or f32 entries).
//! Only the numerical factors are learner inputs. Actions, substitutions
//! and planning results are retained separately for the offline audit.
use crate::{Result, encoder::Record, io, play::Menu, player::Decision};
use rustmage::Action;
use serde::Serialize;
use serde_json::Value;
use std::{io::Write, path::Path};

#[derive(Default)]
pub(crate) struct Trace {
    pub(crate) belief: crate::belief_rl::Samples,
    pub(crate) pending: Pending,
    rows: Vec<u8>,
    count: u32,
    last_revision: Option<u64>,
}

#[derive(Default)]
pub(crate) struct Pending {
    factors: Vec<u8>,
    count: u32,
    menus: Vec<Vec<Value>>,
    pub(crate) guard_dispatch: Option<Action>,
}

fn length(n: usize) -> Result<[u8; 4]> {
    Ok(u32::try_from(n)
        .map_err(|_| "trajectory array too large")?
        .to_le_bytes())
}

impl Pending {
    /// Copy a borrowed record while the codec still owns the exact buffers
    /// used for inference. Only nontrivial draws enter the joint likelihood.
    pub(crate) fn factor(
        &mut self,
        record: &Record<'_>,
        chosen: usize,
        probabilities: &[f64],
        menu: Option<&[Value]>,
    ) -> Result<()> {
        if probabilities.len() < 2
            || chosen >= probabilities.len()
            || probabilities[chosen] <= 0.
            || probabilities.iter().any(|p| !p.is_finite() || *p < 0.)
            || (probabilities.iter().sum::<f64>() - 1.).abs() > 1e-9
            || record.i(9).len() != probabilities.len() * 3
            || menu.is_some_and(|m| m.len() != probabilities.len())
        {
            return Err("invalid training proposal".into());
        }
        let out = &mut self.factors;
        out.extend_from_slice(&length(chosen)?);
        out.extend_from_slice(&length(probabilities.len())?);
        for p in probabilities {
            out.extend_from_slice(&p.to_le_bytes());
        }
        for k in 0..19 {
            match k {
                2 | 5 | 8 | 12 => {
                    let array = record.f(k);
                    out.extend_from_slice(&length(array.len())?);
                    out.reserve(4 * array.len());
                    for x in array {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                // These codec-only bookkeeping arrays are ignored by both
                // inference paths. The direct encoder does not produce them.
                16 | 17 => out.extend_from_slice(&0u32.to_le_bytes()),
                _ => {
                    let array = record.i(k);
                    out.extend_from_slice(&length(array.len())?);
                    out.reserve(4 * array.len());
                    for x in array {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
            }
        }
        if let Some(m) = menu {
            self.menus.push(m.to_vec());
        }
        self.count += 1;
        Ok(())
    }
}

fn serialize_menu<S: serde::Serializer>(
    m: &Menu,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    use serde::ser::SerializeSeq;
    let mut seq = serializer.serialize_seq(Some(m.len()))?;
    for action in &m.actions {
        seq.serialize_element(action)?;
    }
    if let Some(plan) = &m.attack_all {
        seq.serialize_element(&serde_json::json!({"kind":"AttackAll","cards":plan.cards}))?;
    }
    seq.end()
}

#[derive(Serialize)]
struct Audit<'a> {
    #[serde(serialize_with = "serialize_menu")]
    menu: &'a Menu,
    proposal: usize,
    selected: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    confidence_pick: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    plan_pick: Option<usize>,
    dispatch: &'a Action,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    conditional_menus: &'a Vec<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    failure: Option<&'a str>,
}

impl Trace {
    pub(crate) fn begin(&mut self) -> &mut Pending {
        let p = &mut self.pending;
        p.factors.clear();
        p.menus.clear();
        p.count = 0;
        p.guard_dispatch = None;
        p
    }

    /// Called only after a successful real dispatch. Guard-only and
    /// singleton menus have no draw, even when the engine advanced.
    pub(crate) fn commit(
        &mut self,
        menu: &Menu,
        selected: usize,
        latest: Option<&Decision>,
        confidence_pick: Option<usize>,
        plan_pick: Option<usize>,
    ) -> Result<()> {
        let p = &self.pending;
        if p.count == 0 {
            if menu.len() > 1 {
                return Err("missing training proposal".into());
            }
            return Ok(());
        }
        if self.last_revision.is_some_and(|last| last >= menu.revision)
            || menu.base >= menu.len()
            || selected >= menu.len()
            || (menu.factored && p.menus.len() != p.count as usize)
            || (!menu.factored && (p.count != 1 || !p.menus.is_empty()))
        {
            return Err("inconsistent trajectory decision".into());
        }
        let attempt = latest.filter(|d| d.revision == menu.revision);
        // Keep the sampled PPO proposal and record the confidence rule
        // separately. A deterministic policy choice is not a search attempt.
        if confidence_pick.is_some_and(|i| i != selected || attempt.is_some()) {
            return Err("inconsistent confidence choice".into());
        }
        if plan_pick
            .is_some_and(|i| i != selected || attempt.is_some() || confidence_pick.is_some())
        {
            return Err("inconsistent plan choice".into());
        }
        let changed = menu.base != selected && confidence_pick.is_none() && plan_pick.is_none();
        if attempt.is_some_and(|d| d.failure.is_none() && d.changed) != changed {
            return Err("inconsistent search override".into());
        }
        let flags = u32::from(changed)
            | (u32::from(attempt.is_some()) << 1)
            | (u32::from(attempt.is_some_and(|d| d.failure.is_none())) << 2)
            | (u32::from(menu.factored) << 3)
            | (u32::from(p.guard_dispatch.is_some()) << 4);
        let audit = Audit {
            menu,
            proposal: menu.base,
            selected,
            confidence_pick,
            plan_pick,
            dispatch: p
                .guard_dispatch
                .as_ref()
                .unwrap_or(menu.primitive(selected)?),
            conditional_menus: &p.menus,
            failure: attempt.and_then(|d| d.failure.as_deref()),
        };
        let rows = &mut self.rows;
        rows.extend_from_slice(&length(menu.actor.index())?);
        rows.extend_from_slice(&flags.to_le_bytes());
        rows.extend_from_slice(&menu.revision.to_le_bytes());
        let pos = rows.len();
        rows.extend_from_slice(&[0; 4]);
        serde_json::to_writer(&mut *rows, &audit).map_err(|e| e.to_string())?;
        let n = length(rows.len() - pos - 4)?;
        rows[pos..pos + 4].copy_from_slice(&n);
        rows.extend_from_slice(&p.count.to_le_bytes());
        rows.extend_from_slice(&p.factors);
        self.count += 1;
        self.last_revision = Some(menu.revision);
        Ok(())
    }

    pub(crate) fn decisions(&self) -> u32 {
        self.count
    }

    fn write(&self, mut w: impl Write, reward0: i8) -> Result<()> {
        if !(-1..=1).contains(&reward0) {
            return Err("invalid terminal training reward".into());
        }
        w.write_all(b"BSPPO001").map_err(io)?;
        w.write_all(&i32::from(reward0).to_le_bytes()).map_err(io)?;
        w.write_all(&self.count.to_le_bytes()).map_err(io)?;
        w.write_all(&self.rows).map_err(io)?;
        w.flush().map_err(io)
    }

    pub(crate) fn save(&self, path: &Path, reward0: i8) -> Result<()> {
        #[cfg(not(target_os = "linux"))]
        return self.write(std::fs::File::create(path).map_err(io)?, reward0);
        #[cfg(target_os = "linux")]
        {
            // Stream the existing buffer directly through zlib. Avoid a second
            // uncompressed copy in every concurrent game worker.
            let mut sink = Gzip::open(path)?;
            self.write(&mut sink, reward0)?;
            sink.finish()
        }
    }
}

#[cfg(target_os = "linux")]
#[link(name = "libz.so.1", kind = "dylib", modifiers = "+verbatim")]
unsafe extern "C" {
    fn gzopen(
        path: *const std::ffi::c_char,
        mode: *const std::ffi::c_char,
    ) -> *mut std::ffi::c_void;
    fn gzwrite(handle: *mut std::ffi::c_void, data: *const std::ffi::c_void, n: u32) -> i32;
    fn gzclose(handle: *mut std::ffi::c_void) -> i32;
}
#[cfg(target_os = "linux")]
struct Gzip(*mut std::ffi::c_void);
#[cfg(target_os = "linux")]
impl Gzip {
    fn open(path: &Path) -> Result<Self> {
        let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|e| e.to_string())?;
        let p = unsafe { gzopen(path.as_ptr(), c"wb1".as_ptr()) };
        if p.is_null() {
            return Err("cannot create proposal tape".into());
        }
        Ok(Self(p))
    }
    fn finish(&mut self) -> Result<()> {
        let p = std::mem::replace(&mut self.0, std::ptr::null_mut());
        if !p.is_null() && unsafe { gzclose(p) } != 0 {
            return Err("gzip close failed".into());
        }
        Ok(())
    }
}
#[cfg(target_os = "linux")]
impl Drop for Gzip {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}
#[cfg(target_os = "linux")]
impl Write for Gzip {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if b.is_empty() {
            return Ok(0);
        }
        let n = unsafe {
            gzwrite(
                self.0,
                b.as_ptr().cast(),
                b.len().min(i32::MAX as usize) as u32,
            )
        };
        if n <= 0 {
            return Err(std::io::Error::other("gzip write failed"));
        }
        Ok(n as usize)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::Graph;
    use rustmage::Player;
    use serde_json::json;

    fn menu() -> Menu {
        Menu {
            actions: vec![Action::Pass, Action::AnnounceCast { card: 3 }],
            prior: vec![0.7, 0.3],
            base: 0,
            actor: Player::P1,
            revision: 10,
            factored: false,
            attack_all: None,
            expanded: false,
        }
    }

    fn record() -> Record<'static> {
        let mut graph = Graph::default();
        graph.ints[9] = vec![0; 6];
        graph.floats[0] = vec![-0.25];
        graph.ints[18] = vec![1, 0, 0, 0];
        Record::Direct(Box::new(graph))
    }

    fn word(b: &[u8], pos: usize) -> usize {
        u32::from_le_bytes(b[pos..pos + 4].try_into().unwrap()) as usize
    }

    #[test]
    fn ppo_override_keeps_original_draw_and_committed_action() {
        let m = menu();
        let mut t = Trace::default();
        t.begin().factor(&record(), 0, &m.prior, None).unwrap();
        assert_eq!(t.decisions(), 0);
        let attempt = Decision {
            changed: true,
            revision: 10,
            ..Decision::default()
        };
        t.commit(&m, 1, Some(&attempt), None, None).unwrap();
        let mut b = vec![];
        t.write(&mut b, -1).unwrap();
        assert_eq!(&b[..8], b"BSPPO001");
        assert_eq!(word(&b, 8), u32::MAX as usize);
        assert_eq!(word(&b, 12), 1);
        assert_eq!(word(&b, 16), 1);
        assert_eq!(word(&b, 20), 0b111);
        assert_eq!(word(&b, 24), 10);
        let pos = 36 + word(&b, 32);
        let audit: Value = serde_json::from_slice(&b[36..pos]).unwrap();
        assert_eq!(audit["proposal"], 0);
        assert_eq!(audit["selected"], 1);
        assert_eq!(audit["dispatch"], json!(&m.actions[1]));
        assert_eq!(word(&b, pos), 1);
        assert_eq!(word(&b, pos + 4), 0);
        assert_eq!(word(&b, pos + 8), 2);
        assert_eq!(&b[pos + 12..pos + 20], &0.7f64.to_le_bytes());
        let mut cursor = pos + 28;
        for k in 0..19 {
            let len = word(&b, cursor);
            cursor += 4;
            if k == 2 {
                assert_eq!(len, 1);
                assert_eq!(&b[cursor..cursor + 4], &(-0.25f32).to_le_bytes());
            }
            cursor += 4 * len;
        }
        assert_eq!(cursor, b.len());
        assert!(t.commit(&m, 1, Some(&attempt), None, None).is_err());
    }

    #[test]
    fn confidence_pick_preserves_proposal_without_counting_a_search() {
        let mut m = menu();
        m.prior = vec![0.05, 0.95];
        let mut t = Trace::default();
        t.begin().factor(&record(), 0, &m.prior, None).unwrap();
        assert!(t.commit(&m, 1, None, Some(0), None).is_err());
        t.commit(&m, 1, None, Some(1), None).unwrap();
        let mut b = vec![];
        t.write(&mut b, 1).unwrap();
        assert_eq!(word(&b, 20), 0);
        let pos = 36 + word(&b, 32);
        let audit: Value = serde_json::from_slice(&b[36..pos]).unwrap();
        assert_eq!(audit["proposal"], 0);
        assert_eq!(audit["confidence_pick"], 1);
        assert_eq!(audit["dispatch"], json!(&m.actions[1]));
        assert_eq!(word(&b, pos + 4), 0);
    }

    #[test]
    fn plan_pick_preserves_proposal_and_is_neither_search_nor_confidence() {
        let m = menu();
        let mut t = Trace::default();
        t.begin().factor(&record(), 0, &m.prior, None).unwrap();
        assert!(t.commit(&m, 1, None, Some(1), Some(1)).is_err());
        t.commit(&m, 1, None, None, Some(1)).unwrap();
        let mut b = vec![];
        t.write(&mut b, 1).unwrap();
        assert_eq!(word(&b, 20), 0);
        let pos = 36 + word(&b, 32);
        let audit: Value = serde_json::from_slice(&b[36..pos]).unwrap();
        assert_eq!(audit["proposal"], 0);
        assert_eq!(audit["plan_pick"], 1);
        assert!(audit.get("confidence_pick").is_none());
        assert_eq!(audit["dispatch"], json!(&m.actions[1]));
        assert_eq!(word(&b, pos + 4), 0);
    }

    #[test]
    fn ppo_conditionals_are_one_credit_step_and_forced_is_none() {
        let mut t = Trace::default();
        let mut m = menu();
        m.actions.truncate(1);
        m.prior = vec![1.];
        t.begin();
        t.commit(&m, 0, None, None, None).unwrap();
        assert_eq!(t.decisions(), 0);
        m.revision += 1;
        m.factored = true;
        let p = t.begin();
        let choices = vec![json!({"n":0}), json!({"n":1})];
        for k in [1, 0] {
            p.factor(&record(), k, &[0.25, 0.75], Some(&choices))
                .unwrap();
        }
        t.commit(&m, 0, None, None, None).unwrap();
        assert_eq!(t.decisions(), 1);
        let mut b = vec![];
        t.write(&mut b, 0).unwrap();
        assert_eq!(word(&b, 20), 0b1000);
        assert_eq!(word(&b, 36 + word(&b, 32)), 2);
    }

    #[test]
    fn ppo_discard_uncommitted_draw_and_validate_probabilities() {
        let mut t = Trace::default();
        let mut m = menu();
        t.begin().factor(&record(), 0, &m.prior, None).unwrap();
        assert!(t.commit(&m, 1, None, None, None).is_err());
        m.revision += 1;
        let p = t.begin();
        assert!(p.factor(&record(), 1, &[1., 0.], None).is_err());
        assert!(p.factor(&record(), 0, &[f64::NAN, 1.], None).is_err());
        assert_eq!(t.decisions(), 0);
        assert!(t.write(vec![], 2).is_err());
    }
}
