#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Pure-`std` Rust engine for granular trade-policy simulation and pass-through econometrics.
//!
//! Modules:
//! - [`trq`]: 3-regime Tariff-Rate Quota (TRQ) Mixed Complementarity Problem (MCP) solver,
//!   coupled multi-bilateral Fischer-Burmeister MCP solver, rent allocation models
//!   (license-on-demand, auctioned, historical share), and endogenous fill-rate MLE estimation.
//! - [`roo`]: Rules of Origin (ROO) compliance (RVC build-down / build-up / net-cost /
//!   focused-value, CTC CC/CTH/CTSH, de minimis, cumulation), Conconi et al. (2018)
//!   input-sourcing distortion costs, and endogenous MFN-vs-PTA preference utilization.
//! - [`armington`]: Multi-thousand-HS6 simultaneous bilateral Armington import demand + CET
//!   (Constant Elasticity of Transformation) export supply partial equilibrium solver with
//!   compound/specific duties, AD/CVD duties, CBAM border carbon charges, coupled TRQ/ROO
//!   wedges, volume and sourcing effects, and quasi-linear welfare decomposition.
//! - [`passthrough`]: Amiti-Redding-Weinstein (2019) / Fajgelbaum et al. (2020) multi-way HDFE
//!   panel regression, 2SLS IV, cluster-robust / two-way CGM variance estimation, and
//!   structural tariff/FX pass-through incidence.
//! - [`linalg`] & [`json`]: Pure-`std` dense linear algebra, statistical distributions, and
//!   JSON serialization/deserialization helpers.

pub mod armington;
pub mod inference;
pub mod json;
pub mod linalg;
pub mod passthrough;
pub mod roo;
pub mod trq;

use std::fmt;

/// Error type returned across all `trqroo-core` solvers and parsers.
#[derive(Debug, Clone, PartialEq)]
pub enum TrqrooError {
    /// Invalid or non-finite input specification.
    InvalidInput(String),
    /// Iterative numerical solver failed to reach tolerance.
    ConvergenceFailure {
        /// Name of the solver component.
        solver: &'static str,
        /// Number of iterations attempted.
        iterations: usize,
        /// Final norm or residual achieved.
        residual: f64,
    },
    /// Singular or rank-deficient linear system.
    SingularSystem(String),
    /// JSON parsing or type extraction error.
    JsonError(String),
    /// Filesystem or stream I/O error.
    IoError(String),
}

impl fmt::Display for TrqrooError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::ConvergenceFailure {
                solver,
                iterations,
                residual,
            } => write!(
                f,
                "solver `{solver}` failed to converge after {iterations} iterations (residual={residual:.3e})"
            ),
            Self::SingularSystem(msg) => write!(f, "singular system: {msg}"),
            Self::JsonError(msg) => write!(f, "JSON error: {msg}"),
            Self::IoError(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for TrqrooError {}

impl From<std::io::Error> for TrqrooError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}
pub mod screen;
