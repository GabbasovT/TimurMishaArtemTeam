import numpy as np
from collections import defaultdict, deque  # Use this for effective implementation of L-BFGS
from time import time

try:
    from .utils import get_line_search_tool
except ImportError:
    from utils import get_line_search_tool


def _append_history(history, start_time, x_k, func_k=None, grad_k=None, residual_norm=None, **extra):
    if history is None:
        return
    history['time'].append(time() - start_time)
    if residual_norm is not None:
        history['residual_norm'].append(float(residual_norm))
    if func_k is not None:
        history['func'].append(float(func_k))
    if grad_k is not None:
        history['grad_norm'].append(float(np.linalg.norm(grad_k)))
    if x_k.size <= 2:
        history['x'].append(np.copy(x_k))
    for key, value in extra.items():
        history[key].append(value)


def _bad(value):
    if value is None:
        return True
    if np.isscalar(value):
        return not np.isfinite(value)
    return np.any(~np.isfinite(np.asarray(value)))


def _stop_by_grad(grad_k, grad_0, tolerance):
    grad_norm_sq = float(np.dot(grad_k, grad_k))
    grad_0_norm_sq = float(np.dot(grad_0, grad_0))
    return grad_norm_sq <= tolerance * max(grad_0_norm_sq, 1.0)


def _boundary_tau(point, direction, radius):
    a = float(np.dot(direction, direction))
    b = 2.0 * float(np.dot(point, direction))
    c = float(np.dot(point, point) - radius ** 2)
    discriminant = max(b * b - 4.0 * a * c, 0.0)
    return (-b + np.sqrt(discriminant)) / (2.0 * a)


def _steihaug_toint_step(matvec, grad, radius, tolerance=1e-4, max_iter=None):
    if max_iter is None:
        max_iter = grad.size

    step = np.zeros_like(grad)
    residual = np.copy(grad)
    direction = -residual
    residual_norm_0 = np.linalg.norm(residual)

    if residual_norm_0 == 0.0:
        return step, 'zero_gradient', 0

    for iteration in range(max_iter):
        h_direction = matvec(direction)
        curvature = float(np.dot(direction, h_direction))

        if curvature <= 0.0 or not np.isfinite(curvature):
            tau = _boundary_tau(step, direction, radius)
            return step + tau * direction, 'negative_curvature', iteration + 1

        alpha = float(np.dot(residual, residual)) / curvature
        next_step = step + alpha * direction

        if np.linalg.norm(next_step) >= radius:
            tau = _boundary_tau(step, direction, radius)
            return step + tau * direction, 'boundary', iteration + 1

        next_residual = residual + alpha * h_direction
        if np.linalg.norm(next_residual) <= tolerance * residual_norm_0:
            return next_step, 'inner_success', iteration + 1

        beta = float(np.dot(next_residual, next_residual)) / float(np.dot(residual, residual))
        direction = -next_residual + beta * direction
        step = next_step
        residual = next_residual

    return step, 'inner_iterations_exceeded', max_iter


def _truncated_newton_cg_direction(matvec, grad, eta, max_iter=None):
    if max_iter is None:
        max_iter = grad.size

    direction = -grad.copy()
    residual = matvec(direction) + grad
    residual_norm_0 = np.linalg.norm(grad)
    if residual_norm_0 == 0.0:
        return np.zeros_like(grad), 'zero_gradient', 0
    if np.linalg.norm(residual) <= eta * residual_norm_0:
        return direction, 'inner_success', 0

    cg_direction = -residual
    for iteration in range(max_iter):
        h_cg_direction = matvec(cg_direction)
        curvature = float(np.dot(cg_direction, h_cg_direction))
        if curvature <= 0.0 or not np.isfinite(curvature):
            if float(np.dot(grad, direction)) < 0.0:
                return direction, 'negative_curvature', iteration + 1
            return -grad, 'gradient_fallback', iteration + 1

        residual_norm_sq = float(np.dot(residual, residual))
        alpha = residual_norm_sq / curvature
        direction_next = direction + alpha * cg_direction
        residual_next = residual + alpha * h_cg_direction
        if np.linalg.norm(residual_next) <= eta * residual_norm_0:
            return direction_next, 'inner_success', iteration + 1

        beta = float(np.dot(residual_next, residual_next)) / residual_norm_sq
        cg_direction = -residual_next + beta * cg_direction
        direction = direction_next
        residual = residual_next

    return direction, 'inner_iterations_exceeded', max_iter


def _model_reduction(grad, hess_vec_step, step):
    return -float(np.dot(grad, step) + 0.5 * np.dot(step, hess_vec_step))


def gradient_descent(oracle, x_0, tolerance=1e-4, max_iter=500,
                     line_search_options=None, display=False, trace=False):
    history = defaultdict(list) if trace else None
    line_search_tool = get_line_search_tool(line_search_options)
    x_k = np.asarray(x_0, dtype=np.float64).copy()

    start_time = time()
    func_k = oracle.func(x_k)
    grad_k = np.asarray(oracle.grad(x_k), dtype=np.float64)
    grad_0 = grad_k.copy()
    previous_alpha = None

    for iteration in range(max_iter + 1):
        _append_history(history, start_time, x_k, func_k, grad_k, alpha=np.nan)
        if display:
            print('iteration={} func={:.6e} grad_norm={:.6e}'.format(
                iteration, func_k, np.linalg.norm(grad_k)))
        if _bad(func_k) or _bad(grad_k):
            return x_k, 'computational_error', history
        if _stop_by_grad(grad_k, grad_0, tolerance):
            return x_k, 'success', history
        if iteration == max_iter:
            return x_k, 'iterations_exceeded', history

        direction = -grad_k
        alpha = line_search_tool.line_search(oracle, x_k, direction, previous_alpha=previous_alpha)
        if alpha is None or not np.isfinite(alpha) or alpha <= 0.0:
            return x_k, 'computational_error', history
        if history is not None:
            history['alpha'][-1] = float(alpha)

        x_k = x_k + alpha * direction
        func_k = oracle.func(x_k)
        grad_k = np.asarray(oracle.grad(x_k), dtype=np.float64)
        previous_alpha = alpha if line_search_tool._method == 'Constant' else 2.0 * alpha

    return x_k, 'iterations_exceeded', history


def linear_conjugate_gradients(matvec, b, x_0, tolerance=1e-4, max_iter=None, trace=False, display=False):
    """
    Solves system Ax=b using Conjugate Gradients method.

    Parameters
    ----------
    matvec : function
        Implement matrix-vector product of matrix A and arbitrary vector x
    b : 1-dimensional np.array
        Vector b for the system.
    x_0 : 1-dimensional np.array
        Starting point of the algorithm
    tolerance : float
        Epsilon value for stopping criterion.
        Stop optimization procedure and return x_k when:
         ||Ax_k - b||_2 <= tolerance * ||b||_2
    max_iter : int, or None
        Maximum number of iterations. if max_iter=None, set max_iter to n, where n is
        the dimension of the space
    trace : bool
        If True, the progress information is appended into history dictionary during training.
        Otherwise None is returned instead of history.
    display:  bool
        If True, debug information is displayed during optimization.
        Printing format is up to a student and is not checked in any way.

    Returns
    -------
    x_star : np.array
        The point found by the optimization procedure
    message : string
        'success' or the description of error:
            - 'iterations_exceeded': if after max_iter iterations of the method x_k still doesn't satisfy
                the stopping criterion.
    history : dictionary of lists or None
        Dictionary containing the progress information or None if trace=False.
        Dictionary has to be organized as follows:
            - history['time'] : list of floats, containing time in seconds passed from the start of the method
            - history['residual_norm'] : list of values Euclidian norms ||g(x_k)|| of the gradient on every step of the algorithm
            - history['x'] : list of np.arrays, containing the trajectory of the algorithm. ONLY STORE IF x.size <= 2
    """
    history = defaultdict(list) if trace else None
    x_k = np.asarray(x_0, dtype=np.float64).copy()
    b = np.asarray(b, dtype=np.float64)
    if max_iter is None:
        max_iter = b.size

    start_time = time()
    residual = matvec(x_k) - b
    direction = -residual
    b_norm = np.linalg.norm(b)
    threshold = tolerance * b_norm if b_norm > 0.0 else tolerance

    for iteration in range(max_iter + 1):
        residual_norm = np.linalg.norm(residual)
        _append_history(history, start_time, x_k, residual_norm=residual_norm)
        if display:
            print('iteration={} residual_norm={:.6e}'.format(iteration, residual_norm))

        if residual_norm <= threshold:
            return x_k, 'success', history
        if iteration == max_iter:
            return x_k, 'iterations_exceeded', history

        matvec_direction = matvec(direction)
        denominator = float(np.dot(direction, matvec_direction))
        if denominator <= 0.0 or not np.isfinite(denominator):
            return x_k, 'iterations_exceeded', history

        residual_norm_sq = float(np.dot(residual, residual))
        alpha = residual_norm_sq / denominator
        x_k = x_k + alpha * direction
        residual_next = residual + alpha * matvec_direction
        beta = float(np.dot(residual_next, residual_next)) / residual_norm_sq
        direction = -residual_next + beta * direction
        residual = residual_next

    return x_k, 'iterations_exceeded', history


def nonlinear_conjugate_gradients(oracle, x_0, tolerance=1e-4, max_iter=500,
                                  line_search_options=None, display=False, trace=False):
    """
    Nonlinear Conjugate Gradients method for optimization.

    Parameters
    ----------
    oracle : BaseSmoothOracle-descendant object
        Oracle with .func() and .grad() methods implemented for computing
        function value and its gradient respectively.
    x_0 : 1-dimensional np.array
        Starting point of the algorithm
    tolerance : float
        Epsilon value for stopping criterion.
    max_iter : int
        Maximum number of iterations.
    line_search_options : dict, LineSearchTool or None
        Dictionary with line search options. See LineSearchTool class for details.
    display : bool
        If True, debug information is displayed during optimization.
    trace:  bool
        If True, the progress information is appended into history dictionary during training.

    Returns
    -------
    x_star : np.array
        The point found by the optimization procedure
    message : string
        'success' or 'iterations_exceeded'
    history : dictionary of lists or None
        Contains history['func'], history['time'], history['grad_norm'], history['x']
    """
    history = defaultdict(list) if trace else None
    line_search_tool = get_line_search_tool(line_search_options)
    x_k = np.asarray(x_0, dtype=np.float64).copy()

    start_time = time()
    func_k = oracle.func(x_k)
    grad_k = np.asarray(oracle.grad(x_k), dtype=np.float64)
    grad_0 = grad_k.copy()
    direction = -grad_k
    previous_alpha = None

    for iteration in range(max_iter + 1):
        _append_history(history, start_time, x_k, func_k, grad_k, alpha=np.nan)
        if display:
            print('iteration={} func={:.6e} grad_norm={:.6e}'.format(
                iteration, func_k, np.linalg.norm(grad_k)))

        if _bad(func_k) or _bad(grad_k):
            return x_k, 'computational_error', history
        if _stop_by_grad(grad_k, grad_0, tolerance):
            return x_k, 'success', history
        if iteration == max_iter:
            return x_k, 'iterations_exceeded', history

        if float(np.dot(direction, grad_k)) >= 0.0:
            direction = -grad_k

        alpha = line_search_tool.line_search(oracle, x_k, direction, previous_alpha=previous_alpha)
        if alpha is None:
            direction = -grad_k
            alpha = line_search_tool.line_search(oracle, x_k, direction, previous_alpha=previous_alpha)
        if alpha is None or not np.isfinite(alpha) or alpha <= 0.0:
            return x_k, 'computational_error', history
        if history is not None:
            history['alpha'][-1] = float(alpha)

        x_next = x_k + alpha * direction
        grad_next = np.asarray(oracle.grad(x_next), dtype=np.float64)
        func_next = oracle.func(x_next)
        denominator = float(np.dot(grad_k, grad_k))
        beta = 0.0 if denominator == 0.0 else float(np.dot(grad_next, grad_next - grad_k)) / denominator
        if beta < 0.0 or not np.isfinite(beta):
            beta = 0.0

        direction_next = -grad_next + beta * direction
        if float(np.dot(direction_next, grad_next)) >= 0.0:
            direction_next = -grad_next

        x_k, grad_k, func_k, direction = x_next, grad_next, func_next, direction_next
        previous_alpha = alpha if line_search_tool._method == 'Constant' else 2.0 * alpha

    return x_k, 'iterations_exceeded', history


def lbfgs(oracle, x_0, tolerance=1e-4, max_iter=500, memory_size=10,
          line_search_options=None, display=False, trace=False):
    """
    Limited-memory Broyden–Fletcher–Goldfarb–Shanno's method for optimization.

    Parameters
    ----------
    oracle : BaseSmoothOracle-descendant object
        Oracle with .func() and .grad() methods implemented for computing
        function value and its gradient respectively.
    x_0 : 1-dimensional np.array
        Starting point of the algorithm
    tolerance : float
        Epsilon value for stopping criterion.
    max_iter : int
        Maximum number of iterations.
    memory_size : int
        The length of directions history in L-BFGS method.
    line_search_options : dict, LineSearchTool or None
        Dictionary with line search options. See LineSearchTool class for details.
    display : bool
        If True, debug information is displayed during optimization.
        Printing format is up to a student and is not checked in any way.
    trace:  bool
        If True, the progress information is appended into history dictionary during training.
        Otherwise None is returned instead of history.

    Returns
    -------
    x_star : np.array
        The point found by the optimization procedure
    message : string
        'success' or the description of error:
            - 'iterations_exceeded': if after max_iter iterations of the method x_k still doesn't satisfy
              the stopping criterion.
    history : dictionary of lists or None
        Dictionary containing the progress information or None if trace=False.
        Dictionary has to be organized as follows:
            - history['func'] : list of function values f(x_k) on every step of the algorithm
            - history['time'] : list of floats, containing time in seconds passed from the start of the method
            - history['grad_norm'] : list of values Euclidian norms ||g(x_k)|| of the gradient on every step of the algorithm
            - history['x'] : list of np.arrays, containing the trajectory of the algorithm. ONLY STORE IF x.size <= 2
    """
    history = defaultdict(list) if trace else None
    line_search_tool = get_line_search_tool(line_search_options)
    x_k = np.asarray(x_0, dtype=np.float64).copy()

    start_time = time()
    func_k = oracle.func(x_k)
    grad_k = np.asarray(oracle.grad(x_k), dtype=np.float64)
    grad_0 = grad_k.copy()
    s_history = deque(maxlen=memory_size)
    y_history = deque(maxlen=memory_size)
    rho_history = deque(maxlen=memory_size)
    previous_alpha = None

    for iteration in range(max_iter + 1):
        _append_history(history, start_time, x_k, func_k, grad_k, alpha=np.nan)
        if display:
            print('iteration={} func={:.6e} grad_norm={:.6e}'.format(
                iteration, func_k, np.linalg.norm(grad_k)))

        if _bad(func_k) or _bad(grad_k):
            return x_k, 'computational_error', history
        if _stop_by_grad(grad_k, grad_0, tolerance):
            return x_k, 'success', history
        if iteration == max_iter:
            return x_k, 'iterations_exceeded', history

        q = grad_k.copy()
        alphas = []
        for s_i, y_i, rho_i in zip(reversed(s_history), reversed(y_history), reversed(rho_history)):
            alpha_i = rho_i * float(np.dot(s_i, q))
            alphas.append(alpha_i)
            q = q - alpha_i * y_i

        if len(s_history) > 0:
            s_last = s_history[-1]
            y_last = y_history[-1]
            yy = float(np.dot(y_last, y_last))
            gamma = float(np.dot(s_last, y_last)) / yy if yy > 0.0 else 1.0
        else:
            gamma = 1.0

        r = gamma * q
        for s_i, y_i, rho_i, alpha_i in zip(s_history, y_history, rho_history, reversed(alphas)):
            beta_i = rho_i * float(np.dot(y_i, r))
            r = r + s_i * (alpha_i - beta_i)

        direction = -r
        if _bad(direction) or float(np.dot(direction, grad_k)) >= 0.0:
            direction = -grad_k

        alpha = line_search_tool.line_search(oracle, x_k, direction, previous_alpha=previous_alpha)
        if alpha is None or not np.isfinite(alpha) or alpha <= 0.0:
            return x_k, 'computational_error', history
        if history is not None:
            history['alpha'][-1] = float(alpha)

        x_next = x_k + alpha * direction
        grad_next = np.asarray(oracle.grad(x_next), dtype=np.float64)
        func_next = oracle.func(x_next)
        s_k = x_next - x_k
        y_k = grad_next - grad_k
        curvature = float(np.dot(s_k, y_k))

        if memory_size > 0 and np.isfinite(curvature) and curvature > 1e-12:
            s_history.append(s_k)
            y_history.append(y_k)
            rho_history.append(1.0 / curvature)

        x_k, grad_k, func_k = x_next, grad_next, func_next
        previous_alpha = alpha if line_search_tool._method == 'Constant' else 2.0 * alpha

    return x_k, 'iterations_exceeded', history


def hessian_free_newton(oracle, x_0, tolerance=1e-4, max_iter=500, 
                        line_search_options=None, display=False, trace=False):
    """
    Hessian Free method for optimization.

    Parameters
    ----------
    oracle : BaseSmoothOracle-descendant object
        Oracle with .func(), .grad() and .hess_vec() methods implemented for computing
        function value, its gradient and matrix product of the Hessian times vector respectively.
    x_0 : 1-dimensional np.array
        Starting point of the algorithm
    tolerance : float
        Epsilon value for stopping criterion.
    max_iter : int
        Maximum number of iterations.
    line_search_options : dict, LineSearchTool or None
        Dictionary with line search options. See LineSearchTool class for details.
    display : bool
        If True, debug information is displayed during optimization.
        Printing format is up to a student and is not checked in any way.
    trace:  bool
        If True, the progress information is appended into history dictionary during training.
        Otherwise None is returned instead of history.

    Returns
    -------
    x_star : np.array
        The point found by the optimization procedure
    message : string
        'success' or the description of error:
            - 'iterations_exceeded': if after max_iter iterations of the method x_k still doesn't satisfy
              the stopping criterion.
    history : dictionary of lists or None
        Dictionary containing the progress information or None if trace=False.
        Dictionary has to be organized as follows:
            - history['func'] : list of function values f(x_k) on every step of the algorithm
            - history['time'] : list of floats, containing time in seconds passed from the start of the method
            - history['grad_norm'] : list of values Euclidian norms ||g(x_k)|| of the gradient on every step of the algorithm
            - history['x'] : list of np.arrays, containing the trajectory of the algorithm. ONLY STORE IF x.size <= 2
    """
    history = defaultdict(list) if trace else None
    line_search_tool = get_line_search_tool(line_search_options)
    x_k = np.asarray(x_0, dtype=np.float64).copy()

    start_time = time()
    func_k = oracle.func(x_k)
    grad_k = np.asarray(oracle.grad(x_k), dtype=np.float64)
    grad_0 = grad_k.copy()
    previous_alpha = 1.0

    for iteration in range(max_iter + 1):
        _append_history(
            history,
            start_time,
            x_k,
            func_k,
            grad_k,
            alpha=np.nan,
            inner_iterations=0,
            inner_message='not_started',
        )
        if display:
            print('iteration={} func={:.6e} grad_norm={:.6e}'.format(
                iteration, func_k, np.linalg.norm(grad_k)))

        if _bad(func_k) or _bad(grad_k):
            return x_k, 'computational_error', history
        if _stop_by_grad(grad_k, grad_0, tolerance):
            return x_k, 'success', history
        if iteration == max_iter:
            return x_k, 'iterations_exceeded', history

        matvec = lambda v: np.asarray(oracle.hess_vec(x_k, v), dtype=np.float64)
        eta = min(0.5, np.sqrt(np.linalg.norm(grad_k)))
        direction = None
        inner_message = 'not_started'
        inner_iterations = 0
        for _ in range(6):
            direction, inner_message, inner_iterations = _truncated_newton_cg_direction(
                matvec,
                grad_k,
                eta=max(eta, 1e-12),
                max_iter=x_k.size,
            )
            if not _bad(direction) and float(np.dot(direction, grad_k)) < 0.0:
                break
            eta *= 0.1

        if direction is None or _bad(direction) or np.linalg.norm(direction) == 0.0 or float(np.dot(direction, grad_k)) >= 0.0:
            direction = -grad_k
            inner_message = 'gradient_fallback'

        alpha = line_search_tool.line_search(oracle, x_k, direction, previous_alpha=previous_alpha)
        if alpha is None or not np.isfinite(alpha) or alpha <= 0.0:
            direction = -grad_k
            alpha = line_search_tool.line_search(oracle, x_k, direction, previous_alpha=previous_alpha)
            if alpha is None or not np.isfinite(alpha) or alpha <= 0.0:
                return x_k, 'computational_error', history

        if history is not None:
            history['alpha'][-1] = float(alpha)
            history['inner_iterations'][-1] = inner_iterations
            history['inner_message'][-1] = inner_message

        x_next = x_k + alpha * direction
        func_next = oracle.func(x_next)
        grad_next = np.asarray(oracle.grad(x_next), dtype=np.float64)
        if _bad(x_next) or _bad(func_next) or _bad(grad_next):
            return x_k, 'computational_error', history

        x_k, func_k, grad_k = x_next, func_next, grad_next
        previous_alpha = 1.0

    return x_k, 'iterations_exceeded', history


def steihaug_toint_trust_region(oracle, x_0, tolerance=1e-4, max_iter=500,
                                delta_0=1.0, delta_max=1e3,
                                display=False, trace=False):
    history = defaultdict(list) if trace else None
    x_k = np.asarray(x_0, dtype=np.float64).copy()
    delta = float(delta_0)

    start_time = time()
    func_k = oracle.func(x_k)
    grad_k = np.asarray(oracle.grad(x_k), dtype=np.float64)
    grad_0 = grad_k.copy()

    for iteration in range(max_iter + 1):
        _append_history(
            history,
            start_time,
            x_k,
            func_k,
            grad_k,
            trust_radius=delta,
            rho=np.nan,
            accepted=False,
            inner_iterations=0,
            inner_message='not_started',
        )
        if display:
            print('iteration={} func={:.6e} grad_norm={:.6e} delta={:.3e}'.format(
                iteration, func_k, np.linalg.norm(grad_k), delta))

        if _bad(func_k) or _bad(grad_k):
            return x_k, 'computational_error', history
        if _stop_by_grad(grad_k, grad_0, tolerance):
            return x_k, 'success', history
        if iteration == max_iter:
            return x_k, 'iterations_exceeded', history

        matvec = lambda v: np.asarray(oracle.hess_vec(x_k, v), dtype=np.float64)
        eta = min(0.5, np.sqrt(np.linalg.norm(grad_k)))
        step, inner_message, inner_iterations = _steihaug_toint_step(
            matvec,
            grad_k,
            delta,
            tolerance=max(eta, 1e-12),
            max_iter=x_k.size,
        )
        hess_vec_step = matvec(step)
        predicted = _model_reduction(grad_k, hess_vec_step, step)

        if history is not None:
            history['inner_iterations'][-1] = inner_iterations
            history['inner_message'][-1] = inner_message

        if predicted <= 0.0 or not np.isfinite(predicted) or _bad(step):
            delta = max(0.25 * delta, 1e-12)
            if history is not None:
                history['trust_radius'][-1] = delta
                history['rho'][-1] = -np.inf
            continue

        trial_x = x_k + step
        trial_func = oracle.func(trial_x)
        if _bad(trial_x) or _bad(trial_func):
            delta = max(0.25 * delta, 1e-12)
            if history is not None:
                history['trust_radius'][-1] = delta
                history['rho'][-1] = -np.inf
            continue

        actual = float(func_k - trial_func)
        rho = actual / predicted
        on_boundary = np.linalg.norm(step) >= 0.99 * delta

        if rho < 0.25:
            delta = max(0.25 * delta, 1e-12)
        elif rho > 0.75 and on_boundary:
            delta = min(2.0 * delta, delta_max)

        if history is not None:
            history['rho'][-1] = float(rho)
            history['trust_radius'][-1] = float(delta)

        if rho > 0.0:
            x_k = trial_x
            func_k = trial_func
            grad_k = np.asarray(oracle.grad(x_k), dtype=np.float64)
            if history is not None:
                history['accepted'][-1] = True
        if _bad(grad_k):
            return x_k, 'computational_error', history

    return x_k, 'iterations_exceeded', history
