import numpy as np

try:
    import scipy.optimize as _scipy_optimize
except ImportError:
    _scipy_optimize = None


def _is_bad(value):
    if value is None:
        return True
    if np.isscalar(value):
        return not np.isfinite(value)
    return np.any(~np.isfinite(np.asarray(value)))


def _armijo_search(oracle, x_k, d_k, c1, alpha_0):
    phi_0 = oracle.func_directional(x_k, d_k, 0.0)
    derphi_0 = oracle.grad_directional(x_k, d_k, 0.0)
    if _is_bad(phi_0) or _is_bad(derphi_0) or derphi_0 >= 0.0:
        return None

    alpha = float(alpha_0)
    while alpha >= 1e-18:
        phi_alpha = oracle.func_directional(x_k, d_k, alpha)
        if not _is_bad(phi_alpha) and phi_alpha <= phi_0 + c1 * alpha * derphi_0:
            return alpha
        alpha *= 0.5
    return None


def _wolfe_search(oracle, x_k, d_k, c1, c2):
    f_k = oracle.func(x_k)
    g_k = oracle.grad(x_k)
    if _is_bad(f_k) or _is_bad(g_k):
        return None

    if _scipy_optimize is not None:
        try:
            alpha = _scipy_optimize.line_search(
                lambda x: oracle.func(x),
                lambda x: oracle.grad(x),
                x_k,
                d_k,
                gfk=g_k,
                old_fval=f_k,
                c1=c1,
                c2=c2,
            )[0]
        except Exception:
            alpha = None

        if alpha is not None and np.isfinite(alpha) and alpha > 0.0:
            return float(alpha)

    phi_0 = float(f_k)
    derphi_0 = float(np.dot(g_k, d_k))
    if derphi_0 >= 0.0:
        return None

    def phi(alpha):
        return oracle.func_directional(x_k, d_k, alpha)

    def derphi(alpha):
        return oracle.grad_directional(x_k, d_k, alpha)

    def zoom(alpha_low, alpha_high, phi_low):
        for _ in range(30):
            alpha = 0.5 * (alpha_low + alpha_high)
            phi_alpha = phi(alpha)
            if _is_bad(phi_alpha):
                alpha_high = alpha
                continue
            if phi_alpha > phi_0 + c1 * alpha * derphi_0 or phi_alpha >= phi_low:
                alpha_high = alpha
                continue
            derphi_alpha = derphi(alpha)
            if _is_bad(derphi_alpha):
                alpha_high = alpha
                continue
            if abs(derphi_alpha) <= -c2 * derphi_0:
                return float(alpha)
            if derphi_alpha * (alpha_high - alpha_low) >= 0.0:
                alpha_high = alpha_low
            alpha_low = alpha
            phi_low = phi_alpha
        return None

    alpha_previous = 0.0
    phi_previous = phi_0
    alpha = 1.0
    for iteration in range(30):
        phi_alpha = phi(alpha)
        if _is_bad(phi_alpha):
            return zoom(alpha_previous, alpha, phi_previous)
        if phi_alpha > phi_0 + c1 * alpha * derphi_0 or (iteration > 0 and phi_alpha >= phi_previous):
            return zoom(alpha_previous, alpha, phi_previous)
        derphi_alpha = derphi(alpha)
        if _is_bad(derphi_alpha):
            return zoom(alpha_previous, alpha, phi_previous)
        if abs(derphi_alpha) <= -c2 * derphi_0:
            return float(alpha)
        if derphi_alpha >= 0.0:
            return zoom(alpha, alpha_previous, phi_alpha)
        alpha_previous = alpha
        phi_previous = phi_alpha
        alpha *= 2.0

    return None


class LineSearchTool(object):
    """
    Line search tool for adaptively tuning the step size of the algorithm.

    method : String containing 'Wolfe', 'Armijo' or 'Constant'
        Method of tuning step-size.
        Must be be one of the following strings:
            - 'Wolfe' -- enforce strong Wolfe conditions;
            - 'Armijo" -- adaptive Armijo rule;
            - 'Constant' -- constant step size.
            - 'Best' -- optimal step size inferred via analytical minimization.
    kwargs :
        Additional parameters of line_search method:
 
        If method == 'Wolfe':
            c1, c2 : Constants for strong Wolfe conditions
            alpha_0 : Starting point for the backtracking procedure
                to be used in Armijo method in case of failure of Wolfe method.
        If method == 'Armijo':
            c1 : Constant for Armijo rule
            alpha_0 : Starting point for the backtracking procedure.
        If method == 'Constant':
            c : The step size which is returned on every step.
    """
    def __init__(self, method='Wolfe', **kwargs):
        self._method = method
        if self._method == 'Wolfe':
            self.c1 = kwargs.get('c1', 1e-4)
            self.c2 = kwargs.get('c2', 0.9)
            self.alpha_0 = kwargs.get('alpha_0', 1.0)
        elif self._method == 'Armijo':
            self.c1 = kwargs.get('c1', 1e-4)
            self.alpha_0 = kwargs.get('alpha_0', 1.0)
        elif self._method == 'Constant':
            self.c = kwargs.get('c', 1.0)
        elif self._method == 'Best':
            self.alpha_0 = kwargs.get('alpha_0', 1.0)
        else:
            raise ValueError('Unknown method {}'.format(method))

    @classmethod
    def from_dict(cls, dict):
        return cls(**dict)

    def to_dict(self):
        return self.__dict__

    def line_search(self, oracle, x_k, d_k, previous_alpha=None):
        """
        Finds the step size alpha for a given starting point x_k
        and for a given search direction d_k that satisfies necessary
        conditions for phi(alpha) = oracle.func(x_k + alpha * d_k).

        Parameters
        ----------
        oracle : BaseSmoothOracle-descendant object
            Oracle with .func_directional() and .grad_directional() methods implemented for computing
            function values and its directional derivatives.
        x_k : np.array
            Starting point
        d_k : np.array
            Search direction
        previous_alpha : float or None
            Starting point to use instead of self.alpha_0 to keep the progress from
             previous steps. If None, self.alpha_0, is used as a starting point.

        Returns
        -------
        alpha : float or None if failure
            Chosen step size
        """
        if self._method == 'Constant':
            alpha = float(self.c)
            return alpha if np.isfinite(alpha) and alpha > 0.0 else None

        if self._method == 'Best':
            grad = oracle.grad(x_k)
            hess_d = oracle.hess_vec(x_k, d_k) if hasattr(oracle, 'hess_vec') else oracle.hess(x_k).dot(d_k)
            denom = float(np.dot(d_k, hess_d))
            if _is_bad(grad) or _is_bad(hess_d) or denom <= 0.0:
                return None
            alpha = -float(np.dot(grad, d_k)) / denom
            return alpha if np.isfinite(alpha) and alpha > 0.0 else None

        alpha_0 = self.alpha_0 if previous_alpha is None else previous_alpha
        if not np.isfinite(alpha_0) or alpha_0 <= 0.0:
            alpha_0 = self.alpha_0

        if self._method == 'Armijo':
            return _armijo_search(oracle, x_k, d_k, self.c1, alpha_0)

        alpha = _wolfe_search(oracle, x_k, d_k, self.c1, self.c2)
        if alpha is not None:
            return alpha
        return _armijo_search(oracle, x_k, d_k, self.c1, alpha_0)


def get_line_search_tool(line_search_options=None):
    if line_search_options:
        if type(line_search_options) is LineSearchTool:
            return line_search_options
        else:
            return LineSearchTool.from_dict(line_search_options)
    else:
        return LineSearchTool()
