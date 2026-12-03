// Native acceleration for rcopula's multivariate normal / Student-t CDFs.
//
// The expensive part of a copula CDF in d >= 4 dimensions is Genz's
// separation-of-variables transform, evaluated at a fixed quasi-Monte-Carlo
// sample. For every observation row the transform costs O(n_points * d)
// evaluations of the standard normal CDF and its inverse, and the rows are
// completely independent of one another. That independence is what makes this
// kernel worth compiling: the same work, split across threads, with no change
// to the arithmetic performed on any row.
//
// Determinism is preserved exactly as in the pure-Python implementation: every
// row is computed with the same operations in the same order regardless of how
// many threads run, and the output is written to distinct indices.
//
// Third-party notice
// ------------------
// The complementary error function uses Stephen L. Moshier's Cephes rational
// approximations (the coefficients below are the published Cephes constants,
// also used by SciPy under its BSD licence). The inverse normal CDF uses
// Wichura's AS241 algorithm (Wichura, M. J. (1988), Algorithm AS 241: The
// Percentage Points of the Normal Distribution, Applied Statistics 37(3),
// 477-484). See NOTICE for attribution.
//
// This file is compiled by hatch_build.py into the extension module
// ``rcopula._native``. The pure-Python path remains the fallback whenever the
// extension is unavailable.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <thread>
#include <vector>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Standard normal CDF: Cephes erf/erfc rational approximations.
// ---------------------------------------------------------------------------

namespace {

constexpr double kHalf = 0.5;
constexpr double kOne = 1.0;
constexpr double kTwo = 2.0;

// erfc coefficients for 1 <= x < 8.
const double kP[9] = {
    2.46196981473530512524E-10,
    5.64189564831068821977E-1,
    7.46321056442269912687E0,
    4.86371970985681366614E1,
    1.96520832956077098242E2,
    5.26445194995477358631E2,
    9.34528527171957607540E2,
    1.02755188689515710272E3,
    5.57535335369399327526E2,
};
const double kQ[8] = {
    1.32281951154744992508E1,
    8.67072140885989742329E1,
    3.54937778887819891062E2,
    9.75708501743205489753E2,
    1.82390916687909736289E3,
    2.24633760818710981792E3,
    1.65666309194161350182E3,
    5.57535340817727675546E2,
};
// erfc coefficients for 8 <= x < 28.
const double kR[6] = {
    5.64189583547755073984E-1,
    1.27536670759978104416E0,
    5.01905042251180477414E0,
    6.16021097993053585195E0,
    7.40974269950448939160E0,
    2.97886665372100240670E0,
};
const double kS[6] = {
    2.26052863220117276590E0,
    9.39603524938001434673E0,
    1.20489539808096656605E1,
    1.70814450747565897222E1,
    9.60896809063285878198E0,
    3.36907645100081516050E0,
};
// erf coefficients for |x| <= 1.
const double kT[5] = {
    9.60497373987051638749E0,
    9.00260197203842689217E1,
    2.23200534594684319226E3,
    7.00332514112805075473E3,
    5.55923013010394962768E4,
};
const double kU[5] = {
    3.35617141647503099647E1,
    5.21357949780152679795E2,
    4.59432382970980127987E3,
    2.26290000613890934246E4,
    4.92673942608635921086E4,
};

inline double polevl(double x, const double *c, int n) {
    double ans = c[0];
    for (int i = 1; i <= n; ++i) ans = ans * x + c[i];
    return ans;
}

inline double p1evl(double x, const double *c, int n) {
    double ans = x + c[0];
    for (int i = 1; i < n; ++i) ans = ans * x + c[i];
    return ans;
}

double erfc_cephes(double a);

inline double erf_cephes(double x) {
    if (x < 0.0) return -erf_cephes(-x);
    if (std::fabs(x) > 1.0) return kOne - erfc_cephes(x);
    const double z = x * x;
    return x * polevl(z, kT, 4) / p1evl(z, kU, 5);
}

inline double erfc_cephes(double a) {
    const double x = (a < 0.0) ? -a : a;
    if (x < 1.0) return kOne - erf_cephes(a);
    double z = -a * a;
    // log(DBL_MAX) ~ 709.78; below it the result underflows to exactly zero.
    if (z < -709.78) return (a < 0.0) ? kTwo : 0.0;
    z = std::exp(z);
    double p, q;
    if (x < 8.0) {
        p = polevl(x, kP, 8);
        q = p1evl(x, kQ, 8);
    } else {
        p = polevl(x, kR, 5);
        q = p1evl(x, kS, 6);
    }
    double y = (z * p) / q;
    if (a < 0.0) y = kTwo - y;
    return y;
}

inline double ndtr(double a) {
    const double x = a * 0.70710678118654752440;  // a / sqrt(2)
    const double z = std::fabs(x);
    if (z < 0.70710678118654752440) {
        const double zz = x * x;
        return kHalf + kHalf * (x * polevl(zz, kT, 4) / p1evl(zz, kU, 5));
    }
    const double y = kHalf * erfc_cephes(z);
    return (x > 0.0) ? kOne - y : y;
}

// ---------------------------------------------------------------------------
// Inverse standard normal CDF: Wichura's AS241.
// ---------------------------------------------------------------------------

inline double ndtri(double p) {
    if (p <= 0.0) return -INFINITY;
    if (p >= 1.0) return INFINITY;
    const double q = p - kHalf;
    if (std::fabs(q) <= 0.425) {
        const double r = 0.180625 - q * q;
        return q * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r +
                        67265.770927008700853) * r + 45921.953931549871457) * r +
                      13731.693765509461125) * r + 1971.5909503065514427) * r +
                    133.14166789178437745) * r + 3.387132872796366608)
                / (((((((r * 5226.495278852854561 + 28729.085735721942674) * r +
                        39307.89580009271061) * r + 21213.794301586595867) * r +
                      5394.1960214247511077) * r + 687.1870074920579083) * r +
                    42.313330701600911252) * r + kOne);
    }
    double r = (q < 0.0) ? p : kOne - p;
    r = std::sqrt(-std::log(r));
    double val;
    if (r <= 5.0) {
        r -= 1.6;
        val = (((((((r * 7.7454501427834140764e-4 + .0227238449892691845833) * r +
                   .24178072517745061177) * r + 1.27045825245236838258) * r +
                  3.64784832476320460504) * r + 5.7694972214606914055) * r +
                 4.6303378461565452959) * r + 1.42343711074968357734)
               / (((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r +
                       .0151986665636164571966) * r + .14810397642748007459) * r +
                      .68976733498510000455) * r + 1.6763848301838038494) * r +
                    2.05319162663775882187) * r + kOne);
    } else {
        // Wichura designed this rational for the whole half-line r > 5, and it
        // holds to ~1e-15 relative even at denormal depths (r ~ 27.3); no
        // fallback approximation is needed beyond it.
        r -= 5.0;
        val = (((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r +
                   .0012426609473880784386) * r + .026532189526576123093) * r +
                  .29656057182850489123) * r + 1.7848265399172913358) * r +
                 5.4637849111641143699) * r + 6.6579046435011037772)
               / (((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r +
                       1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r +
                      .0148753612908506148525) * r + .13692988092273580531) * r +
                     .59983220655588793769) * r + kOne);
    }
    return (q < 0.0) ? -val : val;
}

inline double clipped_argument(double value) {
    if (value < 1e-16) return 1e-16;
    if (value > 1.0 - 1e-16) return 1.0 - 1e-16;
    return value;
}

// ``np.clip(x * scale, -cap, cap)`` with the NaN guard the Python code applies.
inline double scaled_limit(double x, double scale, double cap) {
    const double z = x * scale;
    if (std::isnan(z) && !std::isnan(x)) return 0.0;
    if (z > cap) return cap;
    if (z < -cap) return -cap;
    return z;
}

// One row of Genz's separation-of-variables transform.
double genz_row(
    const double *upper,
    const double *chol,
    int d,
    const double *w,
    int n_points,
    int w_stride,
    std::vector<double> &buf
) {
    double *e = buf.data();
    double *y = buf.data() + n_points;                  // row-major per point
    double *prod = buf.data() + static_cast<std::size_t>(n_points) * d;

    const double first = ndtr(upper[0] / chol[0]);
    for (int p = 0; p < n_points; ++p) {
        e[p] = first;
        prod[p] = first;
    }

    for (int i = 1; i < d; ++i) {
        const double diag = chol[i * d + i];
        const double ui = upper[i];
        const double *ci = chol + i * d;
        const double *wi = w + (i - 1);
        for (int p = 0; p < n_points; ++p) {
            const double arg = clipped_argument(wi[p * w_stride] * e[p]);
            const double yi = ndtri(arg);
            double *yp = y + static_cast<std::size_t>(p) * (d - 1);
            yp[i - 1] = yi;
            double dot = 0.0;
            for (int j = 0; j < i; ++j) dot += yp[j] * ci[j];
            const double ep = ndtr((ui - dot) / diag);
            e[p] = ep;
            prod[p] *= ep;
        }
    }

    double sum = 0.0;
    for (int p = 0; p < n_points; ++p) sum += prod[p];
    return sum / n_points;
}

// As above, but the Student-t radial mixture rescales each point's limits.
double genz_row_scaled(
    const double *upper,
    const double *chol,
    int d,
    const double *w,
    const double *scale,
    int n_points,
    int w_stride,
    double cap,
    std::vector<double> &buf
) {
    double *e = buf.data();
    double *y = buf.data() + n_points;
    double *prod = buf.data() + static_cast<std::size_t>(n_points) * d;

    // The radial scale differs per point, so the first coordinate's mass is
    // evaluated point by point rather than once.
    for (int p = 0; p < n_points; ++p) {
        e[p] = ndtr(scaled_limit(upper[0], scale[p], cap) / chol[0]);
        prod[p] = e[p];
    }

    for (int i = 1; i < d; ++i) {
        const double diag = chol[i * d + i];
        const double ui = upper[i];
        const double *ci = chol + i * d;
        const double *wi = w + (i - 1);
        for (int p = 0; p < n_points; ++p) {
            const double arg = clipped_argument(wi[p * w_stride] * e[p]);
            const double yi = ndtri(arg);
            double *yp = y + static_cast<std::size_t>(p) * (d - 1);
            yp[i - 1] = yi;
            double dot = 0.0;
            for (int j = 0; j < i; ++j) dot += yp[j] * ci[j];
            const double ep = ndtr((scaled_limit(ui, scale[p], cap) - dot) / diag);
            e[p] = ep;
            prod[p] *= ep;
        }
    }

    double sum = 0.0;
    for (int p = 0; p < n_points; ++p) sum += prod[p];
    return sum / n_points;
}

// Run ``fn(row, buffer)`` for every row, optionally across threads. Each row
// writes its own output slot and owns its own scratch buffer, so the schedule
// cannot affect any result.
template <typename Fn>
void run_rows(int rows, int threads, std::size_t buffer_size, Fn fn) {
    if (threads <= 1 || rows <= 1) {
        std::vector<double> buf(buffer_size);
        for (int r = 0; r < rows; ++r) fn(r, buf);
        return;
    }
    const int active = std::min(threads, rows);
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(active));
    for (int t = 0; t < active; ++t) {
        pool.emplace_back([&fn, &next, rows, buffer_size]() {
            std::vector<double> buf(buffer_size);
            for (;;) {
                const int r = next.fetch_add(1, std::memory_order_relaxed);
                if (r >= rows) break;
                fn(r, buf);
            }
        });
    }
    for (auto &thread : pool) thread.join();
}

struct Layout {
    int rows;
    int d;
    int n_points;
};

Layout validate(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &upper,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &chol,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &w
) {
    const auto bu = upper.request();
    const auto bc = chol.request();
    const auto bw = w.request();
    if (bu.ndim != 2) throw py::value_error("upper must be a 2-D array (rows, d)");
    if (bc.ndim != 3) throw py::value_error("chol must be a 3-D array (rows, d, d)");
    if (bw.ndim != 2) throw py::value_error("w must be a 2-D array (n_points, d - 1)");
    const int rows = static_cast<int>(bu.shape[0]);
    const int d = static_cast<int>(bu.shape[1]);
    if (static_cast<int>(bc.shape[0]) != rows || static_cast<int>(bc.shape[1]) != d ||
        static_cast<int>(bc.shape[2]) != d) {
        throw py::value_error("chol must have shape (rows, d, d) matching upper");
    }
    if (static_cast<int>(bw.shape[1]) != d - 1) {
        throw py::value_error("w must have d - 1 columns");
    }
    if (d < 2) throw py::value_error("d must be at least 2");
    return {rows, d, static_cast<int>(bw.shape[0])};
}

}  // namespace

// ---------------------------------------------------------------------------
// Python-facing kernels.
// ---------------------------------------------------------------------------

py::array_t<double> genz_batch(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &upper,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &chol,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &w,
    int threads
) {
    const Layout layout = validate(upper, chol, w);
    const auto bu = upper.request();
    const auto bc = chol.request();
    const auto bw = w.request();

    const auto *uptr = static_cast<const double *>(bu.ptr);
    const auto *cptr = static_cast<const double *>(bc.ptr);
    const auto *wptr = static_cast<const double *>(bw.ptr);

    py::array_t<double> out(layout.rows);
    auto *optr = static_cast<double *>(out.request().ptr);

    const std::size_t buffer_size =
        static_cast<std::size_t>(layout.n_points) * static_cast<std::size_t>(layout.d + 1);

    {
        py::gil_scoped_release release;
        run_rows(layout.rows, threads, buffer_size, [&](int r, std::vector<double> &buf) {
            optr[r] = genz_row(
                uptr + static_cast<std::size_t>(r) * layout.d,
                cptr + static_cast<std::size_t>(r) * layout.d * layout.d,
                layout.d,
                wptr,
                layout.n_points,
                layout.d - 1,
                buf
            );
        });
    }
    return out;
}

py::array_t<double> genz_scaled_batch(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &upper,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &chol,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &w,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &scale,
    int threads,
    double cap
) {
    const Layout layout = validate(upper, chol, w);
    const auto bu = upper.request();
    const auto bc = chol.request();
    const auto bw = w.request();
    const auto bs = scale.request();
    if (bs.ndim != 1 || static_cast<int>(bs.shape[0]) != layout.n_points) {
        throw py::value_error("scale must be 1-D with n_points entries");
    }

    const auto *uptr = static_cast<const double *>(bu.ptr);
    const auto *cptr = static_cast<const double *>(bc.ptr);
    const auto *wptr = static_cast<const double *>(bw.ptr);
    const auto *sptr = static_cast<const double *>(bs.ptr);

    py::array_t<double> out(layout.rows);
    auto *optr = static_cast<double *>(out.request().ptr);

    const std::size_t buffer_size =
        static_cast<std::size_t>(layout.n_points) * static_cast<std::size_t>(layout.d + 1);

    {
        py::gil_scoped_release release;
        run_rows(layout.rows, threads, buffer_size, [&](int r, std::vector<double> &buf) {
            optr[r] = genz_row_scaled(
                uptr + static_cast<std::size_t>(r) * layout.d,
                cptr + static_cast<std::size_t>(r) * layout.d * layout.d,
                layout.d,
                wptr,
                sptr,
                layout.n_points,
                layout.d - 1,
                cap,
                buf
            );
        });
    }
    return out;
}

double normal_cdf(double x) { return ndtr(x); }

double normal_ppf(double p) { return ndtri(p); }

int hardware_concurrency() {
    const unsigned int n = std::thread::hardware_concurrency();
    return n == 0 ? 1 : static_cast<int>(n);
}

PYBIND11_MODULE(_native, m) {
    m.doc() = "Compiled kernels for rcopula's multivariate normal/t CDFs.";
    m.attr("__version__") = "1.0.0";

    m.def(
        "genz_batch",
        &genz_batch,
        py::arg("upper"),
        py::arg("chol"),
        py::arg("w"),
        py::arg("threads") = 1,
        "Evaluate Genz's transform for every row; returns one probability per row."
    );
    m.def(
        "genz_scaled_batch",
        &genz_scaled_batch,
        py::arg("upper"),
        py::arg("chol"),
        py::arg("w"),
        py::arg("scale"),
        py::arg("threads") = 1,
        py::arg("cap") = 1e8,
        "Genz's transform with a per-point radial scale (Student-t mixture)."
    );
    m.def("normal_cdf", &normal_cdf, py::arg("x"), "Standard normal CDF (scalar).");
    m.def("normal_ppf", &normal_ppf, py::arg("p"), "Standard normal quantile (scalar).");
    m.def("hardware_concurrency", &hardware_concurrency, "Number of usable CPU cores.");
}
