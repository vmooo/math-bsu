#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>

struct TridiagonalSystem {
    std::vector<double> a, b, c, d;
};

TridiagonalSystem buildSystem(int n) {
    const double h = 1.0 / n;
    const int    N = n - 1;                     
    TridiagonalSystem sys;
    sys.a.resize(N); sys.b.resize(N); sys.c.resize(N); sys.d.resize(N);

    for (int k = 0; k < N; ++k) {
        const int    i  = k + 1;
        const double xi = i * h;

        sys.a[k] = 1.0;                        
        sys.b[k] = -2.0 + xi*h + h*h;         
        sys.c[k] = 1.0 - xi*h;                    
        sys.d[k] = h*h * (4.0 - xi*xi);           
    }

    sys.d[0]     -= sys.a[0]     * 2.0;
    sys.d[N-1]   -= sys.c[N-1]   * 3.0;
    return sys;
}

std::vector<double> thomas(const TridiagonalSystem& sys) {
    const int N = static_cast<int>(sys.a.size());
    std::vector<double> cp(N), dp(N), y(N);

    cp[0] = sys.c[0] / sys.b[0];
    dp[0] = sys.d[0] / sys.b[0];
    for (int k = 1; k < N; ++k) {
        const double denom = sys.b[k] - sys.a[k]*cp[k-1];
        cp[k] = sys.c[k] / denom;
        dp[k] = (sys.d[k] - sys.a[k]*dp[k-1]) / denom;
    }

    y[N-1] = dp[N-1];
    for (int k = N-2; k >= 0; --k)
        y[k] = dp[k] - cp[k]*y[k+1];

    return y;
}

std::vector<double> solve(int n) {
    const auto  sys   = buildSystem(n);
    const auto  yint  = thomas(sys);    
    std::vector<double> y(n + 1);
    y[0] = 2.0;
    for (int k = 0; k < n - 1; ++k) y[k+1] = yint[k];
    y[n] = 3.0;
    return y;
}

double exact(double x) { return x*x + 2.0; }

int main() {

    const int n = 8;
    const double h = 1.0 / n;
    const auto y = solve(n);

    std::cout << "\nDetailed solution for n = 8\n";
    std::cout << std::setw(5)  << "i"
              << std::setw(12) << "x_i"
              << std::setw(16) << "y_i"
              << std::setw(16) << "u(x_i)"
              << std::setw(16) << "|y_i-u|" << "\n";

    for (int i = 0; i <= n; ++i) {
        const double xi = i * h;
        std::cout << std::setw(5)  << i
                  << std::setw(12) << std::fixed      << std::setprecision(4) << xi
                  << std::setw(16) << std::scientific << std::setprecision(6) << y[i]
                  << std::setw(16) << exact(xi)
                  << std::setw(16) << std::fabs(y[i] - exact(xi)) << "\n";
    }
    return 0;
}