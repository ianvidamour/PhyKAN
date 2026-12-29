# Why a sum of PhyKAN edges is centred

Here is the general argument, with no task in it.

## The setting

Any sum of PhyKAN edges, anywhere, for any task:

```
y = b + g₁·φ₁ + g₂·φ₂ + … + gₙ·φₙ
```

where φᵢ is the filter response of edge i to its input, gᵢ its gain and b a bias. The only fact I use about φᵢ is that it is a filter magnitude, so it is positive for every input.

## Step 1. Split each response into its mean and the rest

Write φᵢ = mᵢ + φ̃ᵢ, where mᵢ is the mean of φᵢ over the data and φ̃ᵢ is what remains, with mean zero. Because φᵢ is always positive, mᵢ is positive: it can never be zero.

```
y = (b + g₁·m₁ + … + gₙ·mₙ)  +  (g₁·φ̃₁ + … + gₙ·φ̃ₙ)
          constant part              part that depends on the input
```

Every gain sits in both parts.

## Step 2. What training tells each parameter

Let δ be the error signal at y (the derivative of the loss with respect to y). The gradients are averages over the data:

```
gradient for b  = mean(δ)
gradient for gᵢ = mean(δ·φᵢ) = mᵢ·mean(δ) + mean(δ·φ̃ᵢ)
```

The first term is the bias's gradient, copied into the gain and multiplied by mᵢ. Only the second term says how the output should depend on the input. When mᵢ is large compared with the spread of φ̃ᵢ, every gain mostly receives the bias's instruction, n times over.

## Step 3. Why that slows or stops learning

Near any solution the difficulty of gradient descent is set by the matrix of second moments of what the parameters multiply, here (1, φ₁, …, φₙ):

* one direction, "all gains and the bias together", has size about 1 + m₁² + … + mₙ²;
* the useful directions have the size of the variances of φ̃ᵢ.

The ratio of the two is the condition number. Gradient descent needs a number of steps that grows with it. Adam does not remove this, because it rescales each parameter separately and the problem is a coupling between parameters.

## Step 4. What centring does

Replace φᵢ by φᵢ − mᵢ. Then the gradient for gᵢ is mean(δ·φ̃ᵢ) alone, the bias and the gains are decoupled, and the large direction is gone. The set of functions is unchanged, since the removed constants go into b.

This is a known result for networks in general (LeCun, Bottou, Orr and Müller, "Efficient BackProp", 1998: the signals that weights multiply should have zero mean), and it is the reason normalisation subtracts a mean at all.

## What is specific to PhyKAN

In a standard network the thing a weight multiplies can be made zero-mean beforehand, by standardising inputs or using signed activations. In a PhyKAN the thing a gain multiplies is a filter magnitude, positive by the physics, so mᵢ > 0 in every network and every task.

## How far the claim goes

"Needed" is too strong as a general statement. The difficulty is always present, and its size is the ratio mᵢ / spread of φ̃ᵢ:

* when the inputs cover much of the filter's range, the ratio is small and training succeeds without centring;
* when they cover little of it, the ratio is large and training fails.

So the general statement is: every sum of PhyKAN edges carries this coupling, centring the sum removes it at no cost to the functions the network can represent, and your rule already does so wherever there is a hidden node.
