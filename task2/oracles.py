import numpy as np

try:
    import scipy
except ImportError:
    scipy = None

_MAX_EXP_ARGUMENT = 700.0


def _as_array(x):
    return np.asarray(x, dtype=np.float64)


def _regularized_matrix(matrix, regcoef, size):
    if scipy is not None and scipy.sparse.issparse(matrix):
        return matrix + regcoef * scipy.sparse.eye(size, format='csr')
    return _as_array(matrix) + regcoef * np.eye(size, dtype=np.float64)


def _stable_exp(values):
    return np.exp(np.clip(values, a_min=None, a_max=_MAX_EXP_ARGUMENT))


class BaseSmoothOracle(object):
    """
    Base class for implementation of oracles.
    """
    def func(self, x):
        """
        Computes the value of function at point x.
        """
        raise NotImplementedError('Func oracle is not implemented.')

    def grad(self, x):
        """
        Computes the gradient at point x.
        """
        raise NotImplementedError('Grad oracle is not implemented.')

    def hess(self, x):
        """
        Computes the Hessian matrix at point x.
        """
        raise NotImplementedError('Hessian oracle is not implemented.')

    def func_directional(self, x, d, alpha):
        """
        Computes phi(alpha) = f(x + alpha*d).
        """
        return np.squeeze(self.func(x + alpha * d))

    def grad_directional(self, x, d, alpha):
        """
        Computes phi'(alpha) = (f(x + alpha*d))'_{alpha}
        """
        return np.squeeze(self.grad(x + alpha * d).dot(d))

    def hess_vec(self, x, v):
        """
        Computes matrix-vector product with Hessian matrix f''(x) v
        """
        return self.hess(x).dot(v)


class QuadraticOracle(BaseSmoothOracle):
    """
    Oracle for quadratic function:
       func(x) = 1/2 x^TAx - b^Tx.
    """

    def __init__(self, A, b):
        if scipy is not None and scipy.sparse.issparse(A):
            difference = (A - A.T).tocoo()
            if difference.nnz > 0 and not np.allclose(difference.data, 0.0):
                raise ValueError('A should be a symmetric matrix.')
        elif not np.allclose(A, A.T):
            raise ValueError('A should be a symmetric matrix.')
        self.A = A
        self.b = _as_array(b)

    def func(self, x):
        x = _as_array(x)
        return 0.5 * np.dot(self.A.dot(x), x) - self.b.dot(x)

    def grad(self, x):
        x = _as_array(x)
        return _as_array(self.A.dot(x) - self.b)

    def hess(self, x):
        return self.A


class NonConvexOracle(BaseSmoothOracle):
    """
    Oracle for the Himmelblau function:
        f(x, y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2.
    """

    @staticmethod
    def _coordinates(x):
        x = _as_array(x)
        if x.shape != (2,):
            raise ValueError('NonConvexOracle expects a two-dimensional point.')
        return x[0], x[1]

    def func(self, x):
        x_1, x_2 = self._coordinates(x)
        r_1 = x_1 ** 2 + x_2 - 11.0
        r_2 = x_1 + x_2 ** 2 - 7.0
        return r_1 ** 2 + r_2 ** 2

    def grad(self, x):
        x_1, x_2 = self._coordinates(x)
        r_1 = x_1 ** 2 + x_2 - 11.0
        r_2 = x_1 + x_2 ** 2 - 7.0
        return np.array([
            4.0 * x_1 * r_1 + 2.0 * r_2,
            2.0 * r_1 + 4.0 * x_2 * r_2,
        ], dtype=np.float64)

    def hess(self, x):
        x_1, x_2 = self._coordinates(x)
        return np.array([
            [12.0 * x_1 ** 2 + 4.0 * x_2 - 42.0, 4.0 * (x_1 + x_2)],
            [4.0 * (x_1 + x_2), 12.0 * x_2 ** 2 + 4.0 * x_1 - 26.0],
        ], dtype=np.float64)

    def hess_vec(self, x, v):
        x_1, x_2 = self._coordinates(x)
        v = _as_array(v)
        return np.array([
            (12.0 * x_1 ** 2 + 4.0 * x_2 - 42.0) * v[0] + 4.0 * (x_1 + x_2) * v[1],
            4.0 * (x_1 + x_2) * v[0] + (12.0 * x_2 ** 2 + 4.0 * x_1 - 26.0) * v[1],
        ], dtype=np.float64)


class REG_MODEL_NAMEL2Oracle(BaseSmoothOracle):
    """
    Oracle for Log-Cosh regression loss with l2 regularization.

    Let A and b be parameters of the model (feature matrix
    and labels vector respectively).

    Parameters
    ----------
        matvec_Ax : function
            Computes matrix-vector product Ax, where x is a vector of size n.
        matvec_ATx : function of x
            Computes matrix-vector product A^Tx, where x is a vector of size m.
        matmat_ATsA : function
            Computes matrix-matrix-matrix product A^T * Diag(s) * A,
    """
    def __init__(self, matvec_Ax, matvec_ATx, matmat_ATsA, b, regcoef):
        self.matvec_Ax = matvec_Ax
        self.matvec_ATx = matvec_ATx
        self.matmat_ATsA = matmat_ATsA
        self.b = _as_array(b)
        self.regcoef = float(regcoef)

    def func(self, x):
        x = _as_array(x)
        residual = _as_array(self.matvec_Ax(x)) - self.b
        loss = np.logaddexp(residual, -residual) - np.log(2.0)
        return float(np.mean(loss) + 0.5 * self.regcoef * np.dot(x, x))

    def grad(self, x):
        x = _as_array(x)
        residual = _as_array(self.matvec_Ax(x)) - self.b
        return _as_array(self.matvec_ATx(np.tanh(residual))) / self.b.size + self.regcoef * x

    def hess(self, x):
        x = _as_array(x)
        residual = _as_array(self.matvec_Ax(x)) - self.b
        weights = 1.0 - np.tanh(residual) ** 2
        return _regularized_matrix(self.matmat_ATsA(weights) / self.b.size, self.regcoef, x.size)

    def hess_vec(self, x, v):
        """
        Computes matrix-vector product with Hessian matrix f''(x) v.
        """
        x = _as_array(x)
        v = _as_array(v)
        residual = _as_array(self.matvec_Ax(x)) - self.b
        weights = 1.0 - np.tanh(residual) ** 2
        return _as_array(self.matvec_ATx(weights * _as_array(self.matvec_Ax(v)))) / self.b.size + self.regcoef * v


class CLASS_MODEL_NAMEL2Oracle(BaseSmoothOracle):
    """
    Oracle for exponential classification loss with l2 regularization.

    Let A and b be parameters of the model (feature matrix
    and labels vector respectively).

    Parameters
    ----------
        matvec_Ax : function
            Computes matrix-vector product Ax, where x is a vector of size n.
        matvec_ATx : function of x
            Computes matrix-vector product A^Tx, where x is a vector of size m.
        matmat_ATsA : function
            Computes matrix-matrix-matrix product A^T * Diag(s) * A,
    """
    def __init__(self, matvec_Ax, matvec_ATx, matmat_ATsA, b, regcoef):
        self.matvec_Ax = matvec_Ax
        self.matvec_ATx = matvec_ATx
        self.matmat_ATsA = matmat_ATsA
        self.b = _as_array(b)
        self.regcoef = float(regcoef)

    def func(self, x):
        x = _as_array(x)
        margins = self.b * _as_array(self.matvec_Ax(x))
        loss = _stable_exp(-margins)
        return float(np.mean(loss) + 0.5 * self.regcoef * np.dot(x, x))

    def grad(self, x):
        x = _as_array(x)
        margins = self.b * _as_array(self.matvec_Ax(x))
        weights = _stable_exp(-margins)
        return -_as_array(self.matvec_ATx(self.b * weights)) / self.b.size + self.regcoef * x

    def hess(self, x):
        x = _as_array(x)
        margins = self.b * _as_array(self.matvec_Ax(x))
        weights = (self.b ** 2) * _stable_exp(-margins)
        return _regularized_matrix(self.matmat_ATsA(weights) / self.b.size, self.regcoef, x.size)

    def hess_vec(self, x, v):
        """
        Computes matrix-vector product with Hessian matrix f''(x) v.
        """
        x = _as_array(x)
        v = _as_array(v)
        margins = self.b * _as_array(self.matvec_Ax(x))
        weights = (self.b ** 2) * _stable_exp(-margins)
        return _as_array(self.matvec_ATx(weights * _as_array(self.matvec_Ax(v)))) / self.b.size + self.regcoef * v


LogCoshL2Oracle = REG_MODEL_NAMEL2Oracle
ExponentialL2Oracle = CLASS_MODEL_NAMEL2Oracle


def hess_vec_finite_diff(func, x, v, eps=1e-5):
    """
    Returns approximation of the matrix product 'Hessian times vector'
    using finite differences.
    """
    x = _as_array(x)
    v = _as_array(v)
    result = np.zeros_like(x)
    f_x = func(x)
    f_x_eps_v = func(x + eps * v)

    for i in range(x.size):
        e_i = np.zeros_like(x)
        e_i[i] = 1.0
        result[i] = (
            func(x + eps * v + eps * e_i)
            - f_x_eps_v
            - func(x + eps * e_i)
            + f_x
        ) / (eps ** 2)

    return result
