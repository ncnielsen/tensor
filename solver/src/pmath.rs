//! Portable maths (roadmap 3y-2): the transcendental functions that feed evolved states, the same
//! to the last bit on every platform when the feature `portable-math` is on.
//!
//! The platform's `sin`, `exp`, … differ in the last bit between C libraries (glibc on Linux, the
//! MSVC runtime on Windows), so initial data, and with it a whole run, can differ at round-off
//! between machines. With `portable-math` these methods use the pure-Rust `libm` crate instead,
//! identical everywhere, so runs of the run farm agree bit for bit across machines. Without the
//! feature (the default) they are the platform's functions, exactly as before.
//! `sqrt` and `powi` need nothing: they are correctly rounded or computed the same way everywhere.

/// `x.psin()` instead of `x.sin()` etc.; see the module notes.
pub trait Portable {
    fn psin(self) -> f64;
    fn pcos(self) -> f64;
    fn pexp(self) -> f64;
    fn pln(self) -> f64;
    fn ppowf(self, e: f64) -> f64;
    fn pacos(self) -> f64;
    fn patan2(self, x: f64) -> f64;
}

#[cfg(not(feature = "portable-math"))]
impl Portable for f64 {
    #[inline(always)]
    fn psin(self) -> f64 {
        self.sin()
    }
    #[inline(always)]
    fn pcos(self) -> f64 {
        self.cos()
    }
    #[inline(always)]
    fn pexp(self) -> f64 {
        self.exp()
    }
    #[inline(always)]
    fn pln(self) -> f64 {
        self.ln()
    }
    #[inline(always)]
    fn ppowf(self, e: f64) -> f64 {
        self.powf(e)
    }
    #[inline(always)]
    fn pacos(self) -> f64 {
        self.acos()
    }
    #[inline(always)]
    fn patan2(self, x: f64) -> f64 {
        self.atan2(x)
    }
}

#[cfg(feature = "portable-math")]
impl Portable for f64 {
    #[inline(always)]
    fn psin(self) -> f64 {
        libm::sin(self)
    }
    #[inline(always)]
    fn pcos(self) -> f64 {
        libm::cos(self)
    }
    #[inline(always)]
    fn pexp(self) -> f64 {
        libm::exp(self)
    }
    #[inline(always)]
    fn pln(self) -> f64 {
        libm::log(self)
    }
    #[inline(always)]
    fn ppowf(self, e: f64) -> f64 {
        libm::pow(self, e)
    }
    #[inline(always)]
    fn pacos(self) -> f64 {
        libm::acos(self)
    }
    #[inline(always)]
    fn patan2(self, x: f64) -> f64 {
        libm::atan2(self, x)
    }
}
