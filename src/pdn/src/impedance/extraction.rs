//! The stored port matrix of an extraction: `z.bin` and its port names.
//!
//! `z.bin` is little-endian: `u32` point count, `u32` port count `p`; then
//! per point `f64` Hz and `p²` complex (`f64` re, `f64` im), row-major.

use sim_numerics::Complex64;

/// Ports' impedance matrices over frequency.
#[derive(Clone, Debug)]
pub struct Extraction {
    /// Port names in matrix order.
    pub names: Vec<String>,
    pub freqs: Vec<f64>,
    /// Per frequency, `p × p` row-major.
    pub z: Vec<Vec<Complex64>>,
}

fn u32_at(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4)
        .and_then(|s| s.try_into().ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| "z.bin: truncated".to_owned())
}

fn f64_at(b: &[u8], at: usize) -> Result<f64, String> {
    b.get(at..at + 8)
        .and_then(|s| s.try_into().ok())
        .map(f64::from_le_bytes)
        .ok_or_else(|| "z.bin: truncated".to_owned())
}

impl Extraction {
    /// Reads `z.bin` bytes with the ports' names.
    ///
    /// # Errors
    /// Truncated or trailing data, or a name count unlike the port count.
    pub fn read(bytes: &[u8], names: Vec<String>) -> Result<Self, String> {
        let points = u32_at(bytes, 0)? as usize;
        let p = u32_at(bytes, 4)? as usize;
        if names.len() != p {
            return Err(format!("z.bin: {p} ports, {} names", names.len()));
        }
        let stride = 8 + 16 * p * p;
        if bytes.len() != 8 + points * stride {
            return Err("z.bin: size does not match its counts".into());
        }
        let mut freqs = Vec::with_capacity(points);
        let mut z = Vec::with_capacity(points);
        for k in 0..points {
            let at = 8 + k * stride;
            freqs.push(f64_at(bytes, at)?);
            let m = (0..p * p)
                .map(|i| {
                    let o = at + 8 + 16 * i;
                    Ok(Complex64::new(f64_at(bytes, o)?, f64_at(bytes, o + 8)?))
                })
                .collect::<Result<Vec<_>, String>>()?;
            z.push(m);
        }
        Ok(Self { names, freqs, z })
    }

    /// The matrices as `z.bin` bytes ([`Self::read`]).
    #[must_use]
    pub fn write(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend((self.freqs.len() as u32).to_le_bytes());
        b.extend((self.ports() as u32).to_le_bytes());
        for (f, z) in self.freqs.iter().zip(&self.z) {
            b.extend(f.to_le_bytes());
            for v in z {
                b.extend(v.re.to_le_bytes());
                b.extend(v.im.to_le_bytes());
            }
        }
        b
    }

    /// Number of ports.
    #[must_use]
    pub fn ports(&self) -> usize {
        self.names.len()
    }

    /// The port named `part`.
    #[must_use]
    pub fn port_of(&self, part: &str) -> Option<usize> {
        self.names.iter().position(|n| n == part)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_matrices_read_back() {
        let names = vec!["U1".to_owned(), "C2".to_owned()];
        let of = |k: usize| {
            (0..4)
                .map(|i| Complex64::new((k + i) as f64, -(i as f64)))
                .collect()
        };
        let b = Extraction {
            names: names.clone(),
            freqs: vec![1e6, 2e6],
            z: vec![of(0), of(1)],
        }
        .write();
        assert_eq!(b.len(), 8 + 2 * (8 + 16 * 4));
        let x = Extraction::read(&b, names).unwrap();
        assert_eq!(x.freqs, vec![1e6, 2e6]);
        assert_eq!(x.z[1][3], Complex64::new(4.0, -3.0));
        assert_eq!(x.port_of("C2"), Some(1));
        assert_eq!(x.port_of("C3"), None);
        assert!(Extraction::read(&b[..b.len() - 1], vec!["a".into(), "b".into()]).is_err());
        assert!(Extraction::read(&b, vec!["a".into()]).is_err());
    }
}
