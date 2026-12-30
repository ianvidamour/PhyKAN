# Reparameterization of the PhyKAN filter

The original PhyKAN filter consists of a first-order high-pass filter and a first-order low-pass filter connected in series, with a trainable gain. Its response is given by

$$
B(f)=G
\frac{f}{\sqrt{f^2+H^2}}
\frac{L}{\sqrt{f^2+L^2}},
\tag{1}
$$

where $G$ is the gain and $H,L>0$ are the high-pass and low-pass cutoff frequencies, respectively.

We introduce an alternative parameterization in terms of three physically interpretable quantities, namely the peak amplitude $A$, the centre frequency $f_c$ and the quality factor $Q$, which determines the sharpness of the response.

- **Original filter.** We train the gain $G$, the low-pass cutoff frequency $L$ and the high-pass cutoff frequency $H$.
- **New filter (Q filter).** We train the signed peak amplitude $A$, the centre frequency $f_c$ and the quality factor $Q$.

## Derivation

Expanding the denominator of Equation (1) gives

$$
B(f)=
\frac{GLf}
{\sqrt{f^4+(H^2+L^2)f^2+H^2L^2}}.
$$

Using the identity

$$
H^2+L^2=(H+L)^2-2HL,
$$

we obtain

$$
B(f)=
\frac{GLf}
{\sqrt{(f^2-HL)^2+(H+L)^2f^2}}.
$$

Dividing the numerator and denominator by $(H+L)f$ for $f>0$ gives

$$
B(f)=
\frac{\displaystyle G\frac{L}{H+L}}
{\sqrt{1+\left(\frac{f^2-HL}{(H+L)f}\right)^2}}.
$$

We now define

$$
\boxed{
A=G\frac{L}{H+L},
\qquad
f_c=\sqrt{HL},
\qquad
Q=\frac{\sqrt{HL}}{H+L}.
}
\tag{2}
$$

Substituting these quantities yields

$$
\boxed{
B(f)=
\frac{A}
{\sqrt{1+Q^2\left(\frac{f}{f_c}-\frac{f_c}{f}\right)^2}}
}
\tag{3}
$$

Equations (1) and (3) are therefore algebraically equivalent under the transformation in Equation (2).

## Restriction on filter sharpness

The original parameterization imposes an upper bound on the quality factor. From the arithmetic–geometric mean inequality,

$$
\frac{H+L}{2}\geq\sqrt{HL},
$$

and consequently

$$
\boxed{
Q=\frac{\sqrt{HL}}{H+L}\leq\frac12.
}
\tag{4}
$$

Equality is attained when $H=L$. Thus, irrespective of the values learned during training, the original filter cannot produce responses with $Q>0.5$.

This restriction can also be seen by considering the inverse transformation. From Equation (2),

$$
HL=f_c^2,
\qquad
H+L=\frac{f_c}{Q}.
$$

The two cutoff frequencies are therefore the roots of

$$
x^2-\frac{f_c}{Q}x+f_c^2=0,
$$

giving

$$
\boxed{
H,L=\frac{f_c}{2Q}
\left(1\pm\sqrt{1-4Q^2}\right).
}
\tag{5}
$$

Real cutoff frequencies exist only when $Q\leq0.5$.

## Extended parameterization

We train $A$, $f_c$ and $Q$ directly and independently, allowing

$$
0.1<Q<10.
$$

This reparameterization introduces two changes. First, the peak amplitude, centre frequency and sharpness can be adjusted independently during optimization. Second, relaxing the upper bound on $Q$ permits sharper responses than those attainable with the original cascade.

Both formulations retain **three trainable parameters per filter**.

The original and extended formulations are compared experimentally. Differences in performance may arise from both the parameterization of the optimization problem and the range of attainable filter responses. The present comparison does not isolate their individual contributions.

![The original filter reaches a maximum Q of 0.5 at equal cutoffs. Responses with Q of 0.5, 1 and 4 share a peak and become progressively narrower.](../fourier/figures/figure_filter_sharpness/outputs/filter_sharpness.png)

**Figure 1. Sharpness of a single filter.** **a,** Equation (4) as a function of the cutoff ratio $L/H$. **b,** Equation (3) with the same $A$ and $f_c$ for each curve. At $f=f_c$ the response is $A$ for every $Q$. The dots mark the two half-power frequencies, where the amplitude is $|A|/\sqrt{2}$. Their separation in Hz is $f_c/Q$. Both horizontal axes are logarithmic.

## Implementation note

The [shared implementation](phykan.py) and the [Fourier implementation](../fourier/smoothness/networks.py) store three raw weights per filter. With $s=0.5$, write $g(r)=1/(1+\exp(-r/s))$. Let $M$ denote the gain limit for the layer. The optimizer updates $r_1,r_2,r_3$ jointly. The equations below follow their order in memory.

**Original filter** (gain, low-pass cutoff, high-pass cutoff)

$$
G=M[2g(r_1)-1],\qquad
L=10^{3.65+1.9g(r_2)},\qquad
H=10^{3.65+1.9g(r_3)}.
$$

**Q filter** (signed peak amplitude, centre frequency, quality factor)

$$
A=M[2g(r_1)-1],\qquad
f_c=10^{3.65+1.9g(r_2)},\qquad
Q=10^{-1+2g(r_3)}.
$$

Frequencies are in Hz. In the original filter the gain limit applies to $G$, and the signed peak amplitude is $GL/(H+L)$. In the Q filter the same limit applies directly to $A$. To recover an original filter from Equation (5), the cutoffs and the required gain $G=A(H+L)/L$ must also lie within the allowed ranges.

**Initialization.** For equal cutoffs $H=L$, Equation (2) gives $f_c=L$, $A=G/2$ and $Q=0.5$. The code uses these values at initialization. The original cutoffs receive small independent perturbations, so the two initial responses agree approximately when the cutoffs differ.

[Figure source](../fourier/figures/figure_filter_sharpness/make_figure.py)
