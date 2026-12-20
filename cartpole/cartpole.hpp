// CartPole for the C++ trainer: the same physics as cartpole.py, one place for each language.
// task_params[0] = angle limit in radians (standard 0.2095).
// Numbers in advance(): .05 = pole mass 0.1 kg x half-length 0.5 m; 1.1 = cart and pole mass (kg);
// .5 = half-length; .1 = pole mass; 9.8 = g; .02 s = one of five sub-steps of an action.
namespace task {
constexpr int OBS = 4, MAX_STEPS = 500;
struct State { double x[4]; };
inline void observe(const State &s, double *o) {
    o[0] = s.x[0] / 2.4; o[1] = s.x[1] / 3.; o[2] = s.x[2] / .418; o[3] = s.x[3] / 5.;
}
// Applies action in [-1, 1]; returns true if the episode failed. Reward via reward().
inline bool advance(State &s, double action, const double *task_params) {
    auto &[x, v, theta, omega] = s.x;
    const double force = 5. * action;
    for (int i = 0; i < 5; i++) {
        double sn = std::sin(theta), cs = std::cos(theta);
        double drive = (force + .05 * omega * omega * sn) / 1.1;
        double a = (9.8 * sn - cs * drive) / (.5 * (4. / 3. - .1 * cs * cs / 1.1));
        v = v + .02 * (drive - .05 * a * cs / 1.1);
        omega = omega + .02 * a;
        x = x + .02 * v;
        theta = theta + .02 * omega;
    }
    return std::abs(x) > 2.4 || std::abs(theta) > task_params[0];
}
inline double reward(const State &s, bool failed) {
    auto &[x, v, theta, omega] = s.x;
    return failed ? -1. : 1. - std::abs(x) - .1 * std::abs(v) - std::abs(theta) - .5 * std::abs(omega);
}
}
