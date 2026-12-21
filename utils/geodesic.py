import torch

def _mobius_add(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Möbius addition on the complex unit disk (curvature = 1)."""
    num = a + b
    den = 1.0 + torch.conj(a) * b
    return num / (den + eps * (den.abs() < eps))

def _mobius_scalar_mul(t: torch.Tensor, u: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Möbius scalar multiplication t * u on the complex unit disk (curvature = 1)."""
    norm = u.abs()
    safe_norm = norm.clamp(min=eps, max=1.0 - eps)
    # atanh(r) = 0.5 * log((1 + r) / (1 - r))
    atanh_r = 0.5 * torch.log((1.0 + safe_norm) / (1.0 - safe_norm))
    scaled_r = torch.tanh(t * atanh_r)
    direction = torch.where(norm > eps, u / norm.clamp(min=eps), torch.zeros_like(u))
    return scaled_r * direction

def geodesic_gaussian_manifold(
    mu_a: torch.Tensor,
    sigma_a: torch.Tensor,
    mu_b: torch.Tensor,
    sigma_b: torch.Tensor,
    t_values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    put mu and sigma itself
    when visualize sigma*=sqrt2
    
    Compute points along the geodesic between (mu_a, sigma_a) and (mu_b, sigma_b)
    on the univariate Gaussian manifold under the Fisher information metric.

    Args:
        mu_a, sigma_a: tensors of shape (..., D), sigma_a > 0
        mu_b, sigma_b: tensors of shape (..., D), sigma_b > 0
        t_values: 1D tensor of shape (K,) with values in [0, 1]

    Returns:
        mu_path: shape (K, ..., D)
        sigma_path: shape (K, ..., D)
    """
    sqrt2 = mu_a.new_tensor(2.0).sqrt()

    # Map (mu, sigma) -> half-plane (x, y) with y = sqrt(2) * sigma
    x_a, y_a = mu_a, sqrt2 * sigma_a.clamp(min=1e-6)
    x_b, y_b = mu_b, sqrt2 * sigma_b.clamp(min=1e-6)

    # Half-plane z = x + i*y -> Poincaré disk w = (z - i) / (z + i)
    z_a = torch.complex(x_a, y_a)
    z_b = torch.complex(x_b, y_b)
    i_c = torch.complex(torch.zeros_like(x_a), torch.ones_like(x_a))

    w_a = (z_a - i_c) / (z_a + i_c)
    w_b = (z_b - i_c) / (z_b + i_c)

    # Geodesic displacement in Poincaré disk
    delta = _mobius_add(-w_a, w_b)

    # Expand t to (K, 1, ..., 1) for broadcasting over (..., D)
    view_shape = (t_values.shape[0],) + (1,) * mu_a.ndim
    t_exp = t_values.to(dtype=mu_a.dtype, device=mu_a.device).view(view_shape)

    step = _mobius_scalar_mul(t_exp, delta)
    w_t = _mobius_add(w_a.unsqueeze(0), step)

    # Map back to half-plane z(t) = i * (1 + w) / (1 - w)
    one_c = torch.ones_like(w_t)
    i_t = torch.complex(torch.zeros_like(w_t.real), torch.ones_like(w_t.real))
    z_t = i_t * (one_c + w_t) / (one_c - w_t)

    mu_t = z_t.real
    sigma_t = (z_t.imag / sqrt2).clamp(min=1e-6)
    return mu_t, sigma_t