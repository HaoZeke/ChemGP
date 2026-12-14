//! Optional `rgdesc-core` descriptor front-end for ChemGP Gaussian process surrogates.
//!
//! Exposes exact inverse-distance (`InverseDistanceDescriptor`), SOAP (`SoapDescriptor`),
//! and ACE \(\nu = 3\) (`AceDescriptor`) feature vectors and analytic Jacobians directly
//! to ChemGP kernels and gradient-enhanced GP training.

use rgdesc_core::{
    AceConfig, AceDescriptor, CellSpec, DescError, Descriptor, InverseDistanceConfig,
    InverseDistanceDescriptor, SoapConfig, SoapDescriptor, SystemView,
};

/// Feature vector and flat row-major Jacobian `[D, 3 * n_moving]` for GP kernels.
#[derive(Debug, Clone)]
pub struct DescriptorFeatures {
    pub values: Vec<f64>,
    pub dim: usize,
    pub n_dof: usize,
    pub jacobian_row_major: Vec<f64>,
}

/// Evaluate inverse interatomic distances (`1 / sqrt(r^2 + eps)`) and analytic Jacobian.
pub fn eval_invdist(
    positions: &[[f64; 3]],
    moving_mask: Option<&[bool]>,
    cfg: InverseDistanceConfig,
) -> Result<DescriptorFeatures, DescError> {
    let sys = SystemView::new(positions, None, CellSpec::Free, moving_mask)?;
    let plan = InverseDistanceDescriptor::new(cfg);
    let (values, jac) = plan.compute_with_jacobian(&sys)?;
    let (dim, n_dof) = jac.dim();
    Ok(DescriptorFeatures {
        values,
        dim,
        n_dof,
        jacobian_row_major: jac.iter().copied().collect(),
    })
}

/// Evaluate SOAP power spectrum and analytic Jacobian via `rgdesc-core`.
pub fn eval_soap(
    positions: &[[f64; 3]],
    species: Option<&[u32]>,
    cell: CellSpec,
    moving_mask: Option<&[bool]>,
    cfg: SoapConfig,
) -> Result<DescriptorFeatures, DescError> {
    let sys = SystemView::new(positions, species, cell, moving_mask)?;
    let plan = SoapDescriptor::new(cfg)?;
    let (values, jac) = plan.compute_with_jacobian(&sys)?;
    let (dim, n_dof) = jac.dim();
    Ok(DescriptorFeatures {
        values,
        dim,
        n_dof,
        jacobian_row_major: jac.iter().copied().collect(),
    })
}

/// Evaluate ACE \(\nu = 3\) bispectrum and analytic Jacobian via `rgdesc-core`.
pub fn eval_ace(
    positions: &[[f64; 3]],
    species: Option<&[u32]>,
    cell: CellSpec,
    moving_mask: Option<&[bool]>,
    cfg: AceConfig,
) -> Result<DescriptorFeatures, DescError> {
    let sys = SystemView::new(positions, species, cell, moving_mask)?;
    let plan = AceDescriptor::new(cfg)?;
    let (values, jac) = plan.compute_with_jacobian(&sys)?;
    let (dim, n_dof) = jac.dim();
    Ok(DescriptorFeatures {
        values,
        dim,
        n_dof,
        jacobian_row_major: jac.iter().copied().collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chemgp_rgdesc_invdist_and_soap_eval() {
        let pos = [[0.0, 0.0, 0.0], [1.15, 0.0, 0.0], [2.21, 0.2, 0.0]];
        let z = [1u32, 6, 7];
        let inv = eval_invdist(&pos, None, InverseDistanceConfig::default()).unwrap();
        assert_eq!(inv.dim, 3);
        assert_eq!(inv.n_dof, 9);
        assert_eq!(inv.jacobian_row_major.len(), 27);

        let soap = eval_soap(&pos, Some(&z), CellSpec::Free, None, SoapConfig::default()).unwrap();
        assert!(soap.dim > 0);
        assert_eq!(soap.n_dof, 9);
        assert!(soap.values.iter().all(|x| x.is_finite()));
    }
}
