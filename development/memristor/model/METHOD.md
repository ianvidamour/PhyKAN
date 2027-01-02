# Training through a circuit without a trained copy of it

**Aim.** To train networks of memristor units on the circuit's own equations, without first training a second network to imitate the circuit.

**Where it stands.** Done for the unit of the paper: `unit.py` is the exact solution, written so that a network can be trained through it. Against the paper's trained copy it is exact where the copy is off by 0.83 mV, right at every input where the copy is right only between 0 and 1 V, exact in its gradient where the copy is off by 4% to 11%, and 12 times faster. No network of the paper has been trained again with it.

## The problem

To train a network, the computer needs two things from every unit: its output for a given input, and how that output changes when a setting changes, the gradient. A circuit gives neither directly. Its output is defined only as the solution of its equations.

The submitted paper solved the equations point by point with a numerical solver. That is slow and gives no gradient. Its way out was a trained copy of the circuit, sometimes called a digital twin: solve the circuit 4 million times, train a network to imitate those solutions, and put that network in the place of the circuit. The copy then sits on every connection of the memristor network.

A copy has three costs. It has an error of its own. It knows nothing of the circuit outside the inputs it has seen. And it must be made again, data and training, whenever the circuit or a range changes.

## The method

```
 equations of the circuit ──> solution for one input ──> gradient of the solution ──> training of the network
                               exact formula, or a          from the equations
                               few Newton steps             themselves
```

1. **Where the equations can be solved exactly, use the formula.** The unit of the paper is such a case: its two equations reduce to w + ln w = z, whose solution is a known function, ω(z) (`MODEL.md`). A diode with a resistor is another. The formula is differentiable, so the gradient comes with it.

2. **Where they cannot, find the one unknown by Newton's method.** A measured device law, or a memristor that conducts both ways with a resistance inside, leaves an equation F(x) = 0 with no formula for x. Newton's method, kept inside an interval that contains the solution, reaches the precision of the computer in about 24 steps (`design/cell.py`).

3. **Take the gradient from the equation, not from the steps.** At the solution, F(x, θ) = 0 for every setting θ, so x changes with θ as dx/dθ = −(∂F/∂θ)/(∂F/∂x). In the program: find x without recording the steps, then take one more Newton step that is recorded. That one step carries exactly this gradient, so the cost of the gradient does not grow with the number of steps.

## What was measured

The paper's trained copy against `unit.py`, for the same unit and the same ranges (`check_model.py`, checks 1, 2 and 8).

| | Trained copy | Exact solution |
|---|---|---|
| Work before any network is trained | 4 million solutions of the circuit, then the training of the copy | none |
| Error of the output, inputs 0 to 1 V | 0.83 mV on average; above 5 mV at 0.13% of the points; at most 53 mV | 10⁻¹⁵ V |
| Error of the output, inputs below 0 V | 49 mV on average, up to 217 mV | 10⁻¹⁵ V |
| Error of the output, inputs above 1 V | 12.5 mV on average, up to 124 mV | 10⁻¹⁵ V |
| Error of the gradient | 4% for the input, 11% for the settings | 2 × 10⁻⁹ |
| A million evaluations, one processor | 0.25 s (a network with 16,751 numbers) | 0.02 s |
| A change of the circuit or of a range | new data, new training | one line |

The copy is good where it has data: the networks of the submitted paper computed with the right curve, to within a millivolt. It fails outside, and in those networks the input of a unit has no limit.

## The checks that take the place of validating a copy

1. The solution put back into the equations leaves nothing.
2. The solution agrees with a general root finder that knows nothing of the formula.
3. The gradient agrees with small differences.
4. Limits with known answers: no current through the device gives the straight line; a device without a bend gives the plain resistor.

They are in `model/check_model.py` and `design/checks/equations.py`, and take seconds.

## When a copy is still the right tool

When there is no law to write down: a device whose current depends on what happened during the read, or a circuit known only from a simulator with many nodes. Even then, fit a law to the data first if one fits, as `design/fit_devices.py` does for the measured device, and keep the inputs of the copy inside the range of its data.

## What it means for the paper

The memristor networks of the paper can be trained with `unit.py` in the place of the copy: the same unit with its five settings, a shift and a gain, without the copy's error and valid at any input. The repository's study (`paper_unit/`) already trains through the exact solution, for its stricter unit. Nothing has been run here.
