//! Expand the three interned sparse tables and unmodified actor inputs.
//! This adapter does not receive the recording's choice, labels or old
//! probabilities. The actor needs no access to the private game state.
use crate::ppo::data::{Data, Graph};

#[derive(Default)]
pub struct Record {
    ints: [Vec<i32>; 19],
    floats: [Vec<f32>; 4],
}

impl Record {
    pub(crate) fn fill(&mut self, data: &Data, g: &Graph) {
        for (j, table) in data.bags.iter().enumerate() {
            let k = 3 * j;
            let [splits, columns] = self.ints.get_disjoint_mut([k, k + 1]).unwrap();
            splits.clear();
            splits.push(0);
            columns.clear();
            let values = &mut self.floats[j];
            values.clear();
            for &row in g.i(k) {
                let both = &table.rows[row as usize];
                let (ids, weights) = both.split_at(both.len() / 2);
                columns.extend_from_slice(ids);
                values.extend(weights.iter().map(|&w| f32::from_bits(w as u32)));
                splits.push(columns.len() as i32);
            }
        }
        for k in [9, 10, 11, 13, 14, 15, 18] {
            self.ints[k].clear();
            self.ints[k].extend_from_slice(g.i(k));
        }
        self.floats[3].clear();
        self.floats[3].extend(g.i(12).iter().map(|&w| f32::from_bits(w as u32)));
    }
    pub fn i(&self, k: usize) -> &[i32] {
        &self.ints[k]
    }
    pub fn f(&self, k: usize) -> &[f32] {
        &self.floats[match k {
            2 => 0,
            5 => 1,
            8 => 2,
            12 => 3,
            _ => panic!("not a float graph input"),
        }]
    }
}
