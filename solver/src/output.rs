//! Run output as one HDF5 file (run-file format 2, api_design §10).
//!
//! A run collects named time series (one per observer: a list of columns, one row per sample)
//! and attributes (code version, git commit, the run file). [`RunOutput::write`] writes them
//! atomically (temporary file, then rename) as
//!
//! ```text
//! /                      attributes: every `set_attr` value (strings)
//! /<series>/             attribute "columns": the column names in order
//! /<series>/<column>     1-D float64 dataset, one value per row
//! ```
//!
//! The file is written with the pure-Rust `hdf5-pure` crate (no C library) and read by any HDF5
//! reader (h5py, the C library). Rewriting the whole file is cheap for time series; call
//! `write` at checkpoints and at the end.
use std::collections::BTreeMap;
use std::path::Path;

/// One time series: column names and rows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Series {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<f64>>,
}

/// All output of one run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunOutput {
    attrs: BTreeMap<String, String>,
    series: BTreeMap<String, Series>,
}

impl RunOutput {
    pub fn new() -> Self {
        Self::default()
    }

    /// A string attribute on the root group (e.g. "version", "git_commit", "run_file").
    pub fn set_attr(&mut self, key: &str, value: &str) {
        self.attrs.insert(key.to_string(), value.to_string());
    }

    /// Declare a series and its columns (idempotent if the columns match).
    pub fn declare(&mut self, name: &str, columns: &[&str]) {
        let cols: Vec<String> = columns.iter().map(|c| c.to_string()).collect();
        let s = self.series.entry(name.to_string()).or_insert_with(|| Series { columns: cols.clone(), rows: Vec::new() });
        assert_eq!(s.columns, cols, "series {name} redeclared with other columns");
    }

    /// Append one row to a declared series.
    pub fn push(&mut self, name: &str, row: &[f64]) {
        let s = self.series.get_mut(name).unwrap_or_else(|| panic!("series {name} not declared"));
        assert_eq!(row.len(), s.columns.len(), "series {name}: {} values for {} columns", row.len(), s.columns.len());
        s.rows.push(row.to_vec());
    }

    pub fn series(&self, name: &str) -> Option<&Series> {
        self.series.get(name)
    }

    pub fn attr(&self, key: &str) -> Option<&str> {
        self.attrs.get(key).map(|s| s.as_str())
    }

    /// The HDF5 file image.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        use hdf5_pure::{AttrValue, FileBuilder};
        let mut b = FileBuilder::new();
        for (k, v) in &self.attrs {
            b.set_attr(k, AttrValue::String(v.clone()));
        }
        for (name, s) in &self.series {
            let mut g = b.create_group(name);
            g.set_attr("columns", AttrValue::String(s.columns.join(",")));
            for (c, col) in s.columns.iter().enumerate() {
                let data: Vec<f64> = s.rows.iter().map(|r| r[c]).collect();
                g.create_dataset(col).with_f64_data(&data);
            }
            b.add_group(g.finish());
        }
        b.finish().map_err(|e| format!("HDF5: {e}"))
    }

    /// Write atomically to `path` (a `.tmp` next to it, then rename).
    pub fn write(&self, path: &Path) -> Result<(), String> {
        let bytes = self.to_bytes()?;
        let tmp = path.with_extension("h5.tmp");
        std::fs::write(&tmp, bytes).map_err(|e| format!("{}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Read a file written by [`RunOutput::write`] (attributes and series).
    pub fn read(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(bytes)
    }

    /// Parse an HDF5 file image written by [`RunOutput::to_bytes`].
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        use hdf5_pure::{AttrValue, File};
        let f = File::from_bytes(bytes).map_err(|e| format!("HDF5: {e}"))?;
        let mut out = RunOutput::new();
        let root = f.root();
        for (k, v) in root.attrs().map_err(|e| format!("HDF5: {e}"))? {
            if let AttrValue::String(s) | AttrValue::AsciiString(s) = v {
                out.attrs.insert(k, s);
            }
        }
        for name in root.groups().map_err(|e| format!("HDF5: {e}"))? {
            let g = f.group(&name).map_err(|e| format!("HDF5: {e}"))?;
            let cols = match g.attrs().map_err(|e| format!("HDF5: {e}"))?.get("columns") {
                Some(AttrValue::String(s)) | Some(AttrValue::AsciiString(s)) => s.split(',').map(|c| c.to_string()).collect::<Vec<_>>(),
                _ => return Err(format!("group {name} has no columns attribute")),
            };
            let data: Vec<Vec<f64>> = cols
                .iter()
                .map(|c| f.dataset(&format!("{name}/{c}")).and_then(|d| d.read_f64()).map_err(|e| format!("HDF5: {e}")))
                .collect::<Result<_, _>>()?;
            let n = data.first().map_or(0, |d| d.len());
            let rows = (0..n).map(|i| data.iter().map(|d| d[i]).collect()).collect();
            out.series.insert(name, Series { columns: cols, rows });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Write and read back: every attribute, series, column and value survives exactly.
    #[test]
    fn round_trip() {
        let mut o = RunOutput::new();
        o.set_attr("version", "0.2.0-dev");
        o.set_attr("run_file", "format = 2\n[grid]\nspacing = 0.5\n");
        o.declare("constraints", &["t", "H_rms", "M_rms"]);
        o.declare("horizon", &["t", "M_irr"]);
        for i in 0..5 {
            let t = i as f64 * 0.25;
            o.push("constraints", &[t, 1e-6 / (1.0 + t), 2e-7 * t]);
            o.push("horizon", &[t, 1.0 - 1e-5 * t]);
        }
        let dir = std::env::temp_dir().join(format!("nr_output_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("run.h5");
        o.write(&path).unwrap();
        let back = RunOutput::read(&path).unwrap();
        assert_eq!(back, o);
        assert!(!path.with_extension("h5.tmp").exists());
        std::fs::remove_dir_all(&dir).ok();
    }
}
