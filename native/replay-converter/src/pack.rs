use crate::{
    features::{Record, Sparse},
    util::*,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

#[derive(Default)]
struct Table {
    lookup: HashMap<Vec<u8>, i32>,
    splits: Vec<i32>,
    indices: Vec<i32>,
    values: Vec<f32>,
    row_ids: Vec<i32>,
}
impl Table {
    fn append(&mut self, rows: &[Sparse]) -> usize {
        if self.splits.is_empty() {
            self.splits.push(0)
        }
        let mut bytes = 0;
        for row in rows {
            let mut key = Vec::with_capacity(row.len() * 8);
            for (i, _) in row {
                key.extend(i.to_le_bytes())
            }
            for (_, v) in row {
                key.extend(v.to_le_bytes())
            }
            let id = if let Some(i) = self.lookup.get(&key) {
                *i
            } else {
                let i = self.lookup.len() as i32;
                self.lookup.insert(key, i);
                for (i, v) in row {
                    self.indices.push(*i as i32);
                    self.values.push(*v);
                }
                self.splits.push(self.indices.len() as i32);
                bytes += row.len() * 8 + 4;
                i
            };
            self.row_ids.push(id);
            bytes += 4;
        }
        bytes
    }
}
#[derive(Default)]
pub struct Builder {
    pub count: usize,
    pub bytes: usize,
    tables: HashMap<String, Table>,
    node_splits: Vec<i32>,
    action_splits: Vec<i32>,
    edge_splits: Vec<i32>,
    ref_splits: Vec<i32>,
    roles: Vec<i32>,
    board: Vec<u8>,
    edges: Vec<i32>,
    refs: Vec<i32>,
    ref_values: Vec<f32>,
    action: Vec<i32>,
    kind: Vec<i32>,
    identity_splits: Vec<i32>,
    identity_ids: Vec<i32>,
    identity_base_nodes: Vec<i32>,
    identity_roles: Vec<i32>,
    identity_context: Vec<i32>,
    group: Vec<i64>,
    unique: Vec<i64>,
    positive: Vec<u8>,
    capture: Vec<i32>,
    response: Vec<i32>,
    atomic: Vec<i32>,
    family: Vec<i32>,
    sample_weight: Vec<f32>,
}
impl Builder {
    pub fn append(
        &mut self,
        r: Record,
        positives: &[usize],
        capture: i32,
        response: i32,
        atomic: i32,
        family: i32,
        weight: f32,
    ) {
        if self.count == 0 {
            for split in [
                &mut self.node_splits,
                &mut self.action_splits,
                &mut self.edge_splits,
                &mut self.ref_splits,
                &mut self.identity_splits,
            ] {
                split.push(0);
            }
        }
        let node_offset = *self.node_splits.last().unwrap();
        let identity_offset = *self.identity_splits.last().unwrap();
        for (name, rows) in [
            ("nodes", &r.nodes),
            ("local", &r.local),
            ("context", &r.context),
        ] {
            self.bytes += self.tables.entry(name.into()).or_default().append(rows);
        }
        self.node_splits.push(node_offset + r.nodes.len() as i32);
        self.action_splits
            .push(self.action_splits.last().unwrap() + r.roles.len() as i32);
        self.edge_splits
            .push(self.edge_splits.last().unwrap() + r.edges.len() as i32);
        self.ref_splits
            .push(self.ref_splits.last().unwrap() + r.refs.len() as i32);
        self.roles.extend(r.roles.iter().flatten());
        self.board
            .extend((0..r.nodes.len()).map(|i| u8::from(i > 0 && i <= r.board_nodes)));
        self.edges.extend(r.edges.iter().flatten());
        self.refs.extend(r.refs.iter().flatten());
        self.ref_values.extend(&r.ref_values);
        self.action.push(r.action);
        self.kind.push(r.kind);
        self.identity_splits
            .push(identity_offset + r.identity_ids.len() as i32);
        self.identity_ids.extend(&r.identity_ids);
        self.identity_base_nodes
            .extend(r.identity_base_nodes.iter().map(|i| i + node_offset));
        self.identity_roles.extend(
            r.identity_roles
                .iter()
                .flatten()
                .map(|i| i + identity_offset),
        );
        self.identity_context
            .push(r.identity_context + identity_offset);
        self.group.extend(&r.source_group);
        self.unique.extend(&r.source_unique);
        self.positive
            .extend((0..r.roles.len()).map(|i| u8::from(positives.contains(&i))));
        self.capture.push(capture);
        self.response.push(response);
        self.atomic.push(atomic);
        self.family.push(family);
        self.sample_weight.push(weight);
        self.bytes += r.roles.len() * 12
            + r.nodes.len()
            + r.edges.len() * 12
            + r.refs.len() * 12
            + 32
            + r.source_group.len() * 16
            + r.identity_ids.len() * 8
            + r.identity_roles.len() * 12
            + 4;
        self.count += 1;
    }
    pub fn write(&self, path: &Path) -> Result<Value> {
        ensure!(self.count > 0, "Cannot pack an empty shard");
        std::fs::create_dir_all(path)?;
        let mut files = BTreeMap::new();
        macro_rules! write_array {($name:expr,$data:expr,$dtype:expr,$shape:expr)=>{{let data=$data;let shape:Vec<usize>=$shape;let name=format!("{}.npy",$name);let file=path.join(&name);let mut f=BufWriter::new(File::create(&file)?);header(&mut f,$dtype,&shape)?;for value in data{f.write_all(&value.to_le_bytes())?;}f.flush()?;drop(f);let metadata=json!({"bytes":std::fs::metadata(&file)?.len(),"sha256":digest(&file)?,"dtype":match $dtype{"<i4"=>"int32","<i8"=>"int64","<f4"=>"float32","|b1"=>"bool",_=>unreachable!()},"shape":shape});files.insert(name,metadata);}};}
        for (name, data) in [
            ("node_splits", &self.node_splits),
            ("action_splits", &self.action_splits),
            ("edge_splits", &self.edge_splits),
            ("ref_splits", &self.ref_splits),
            ("action", &self.action),
            ("kind", &self.kind),
            ("identity_splits", &self.identity_splits),
            ("identity_ids", &self.identity_ids),
            ("identity_base_nodes", &self.identity_base_nodes),
            ("identity_context", &self.identity_context),
            ("capture", &self.capture),
            ("response", &self.response),
            ("atomic", &self.atomic),
            ("family", &self.family),
        ] {
            write_array!(name, data, "<i4", vec![data.len()]);
        }
        let deck = vec![0i32; self.count];
        write_array!("deck", &deck, "<i4", vec![self.count]);
        for (name, data, width) in [
            ("roles", &self.roles, 3),
            ("edges", &self.edges, 3),
            ("refs", &self.refs, 2),
            ("identity_roles", &self.identity_roles, 3),
        ] {
            write_array!(name, data, "<i4", vec![data.len() / width, width]);
        }
        for (name, data) in [("board", &self.board), ("positive", &self.positive)] {
            write_array!(name, data, "|b1", vec![data.len()]);
        }
        for (name, data) in [
            ("ref_values", &self.ref_values),
            ("sample_weight", &self.sample_weight),
        ] {
            write_array!(name, data, "<f4", vec![data.len()]);
        }
        for (name, data) in [
            ("source_ability_group", &self.group),
            ("source_ability_unique", &self.unique),
        ] {
            write_array!(name, data, "<i8", vec![data.len()]);
        }
        for (name, table) in &self.tables {
            for (suffix, data) in [
                ("splits", &table.splits),
                ("indices", &table.indices),
                ("row_ids", &table.row_ids),
            ] {
                write_array!(format!("{name}_{suffix}"), data, "<i4", vec![data.len()]);
            }
            write_array!(
                format!("{name}_values"),
                &table.values,
                "<f4",
                vec![table.values.len()]
            );
        }
        Ok(json!(files))
    }
    pub fn candidates(&self) -> usize {
        self.roles.len() / 3
    }
    pub fn weight(&self) -> f64 {
        // Match np.float32 pairwise sum, including its receipt rounding.
        pairwise(&self.sample_weight) as f64
    }
}
fn pairwise(values: &[f32]) -> f32 {
    let n = values.len();
    if n < 8 {
        let mut r = -0f32;
        for v in values {
            r += v;
        }
        return r;
    }
    if n <= 128 {
        let mut r = [0f32; 8];
        r.copy_from_slice(&values[..8]);
        let limit = n - (n % 8);
        for i in (8..limit).step_by(8) {
            for j in 0..8 {
                r[j] += values[i + j];
            }
        }
        let mut sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for v in &values[limit..] {
            sum += v;
        }
        sum
    } else {
        let mid = (n / 2) - (n / 2) % 8;
        pairwise(&values[..mid]) + pairwise(&values[mid..])
    }
}
fn header(f: &mut impl Write, dtype: &str, shape: &[usize]) -> Result<()> {
    let dims = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let tuple = if shape.len() == 1 {
        format!("({dims},)")
    } else {
        format!("({dims})")
    };
    let mut header = format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': {tuple}, }}");
    if !shape.is_empty() {
        header.push_str(&" ".repeat(21 - shape[0].to_string().len()));
    }
    let pad = 64 - (10 + header.len() + 1) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    ensure!(header.len() < 65536, "NPY header too large");
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    Ok(())
}
pub fn read_i32(path: &Path) -> Result<Vec<i32>> {
    let data = std::fs::read(path)?;
    ensure!(data.starts_with(b"\x93NUMPY\x01\x00"), "Expected NPY 1.0");
    let offset = 10 + u16::from_le_bytes([data[8], data[9]]) as usize;
    let h = std::str::from_utf8(&data[10..offset])?;
    ensure!(!h.contains("True"), "Expected C-order partition array");
    if h.contains("'|u1'") || h.contains("'|b1'") {
        return Ok(data[offset..].iter().map(|x| *x as i32).collect());
    }
    ensure!(h.contains("'<i4'"), "Unsupported partition dtype");
    ensure!((data.len() - offset) % 4 == 0, "Truncated partition array");
    Ok(data[offset..]
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}
