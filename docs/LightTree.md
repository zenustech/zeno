# How the light tree chooses a light in fog

A light-tree node sees a single surface shading point in one direction from its center. A fog segment spans a whole range of directions. Which one should the tree use to estimate how useful that node will be?

[`CompactLightBounds::ImportanceVolume`](../zenovis/xinxinoptix/LightTree.h) asks two separate questions.

1. **How close does the segment get to the node?** This gives the distance used in the weight.
2. **Where does the node face the segment most directly?** This gives the angle used in the weight.

These points can be far apart. The tree combines their favorable values to rank a cluster cheaply. [`DirectLighting`](../zenovis/xinxinoptix/Light.h) later samples a scattering point and evaluates the emitter there.

The [candidate derivation](#deriving-the-candidate-distance) finds the direction. The [cosine rewrite](#the-cosine-rewrite-step-by-step) accounts for the size and angular spread of the node. The [probability calculation](#from-a-weight-to-a-probability) shows how the renderer uses the result.

## One ray, two different answers

![A ray passing three units above a node. Its closest point is at four and the axis meets it at eight. Both signed projections of the ray start are drawn in brown.](figures/light-tree-segment.svg)

Work in the plane of the drawing. The same dot products work in 3D.

```cpp
float3 ro = make_float3(0, 0, 0);
float3 rd = make_float3(1, 0, 0);
float tmax = 10;
float3 centroid = make_float3(4, -3, 0);
float3 axis = make_float3(0.8f, 0.6f, 0);
```

The ray travels horizontally. At `t = 4` we are directly above the center, three units away. The light axis rises by 0.6 units for each 0.8 units it travels to the right. To rise three units it must travel another $3 \times 0.8 / 0.6 = 4$ units to the right. At **`t = 8`** we are five units from the center and looking straight down the axis toward the light.

| Distance along the ray | Vector from center to ray point | Length | Projection on the axis | Direction cosine |
|---|---|---:|---:|---:|
| 0, start | $(-4,3)$ | 5 | −1.4 | −0.28 |
| 4, closest | $(0,3)$ | 3 | 1.8 | 0.60 |
| 8, best alignment | $(4,3)$ | 5 | 5 | 1.00 |
| 10, end | $(6,3)$ | $\sqrt{45}$ | 6.6 | ≈ 0.984 |

Notice that the **projection** keeps growing from 5 to 6.6 while the **alignment** gets worse. Dividing the projection by the vector length removes the effect of distance. That is why we maximize the cosine.

### What the four dot products mean

Use `v0 = ro - centroid`, the arrow from the light-tree node center to the start of the segment. Both `rd` and `axis` have unit length. Keep the length of `v0` because it tells us how far we must travel to change direction.

| Code name | Definition | Meaning | Value in the figure |
|---|---|---|---:|
| `startAlongAxis` | `dot(v0, axis)` | Signed distance of the start along the node axis | $-4(0.8)+3(0.6)=-1.4$ |
| `startAlongRay` | `dot(v0, rd)` | Signed distance of the start along the ray direction, measured from the center | $-4$ |
| `axisRayCos` | `dot(rd, axis)` | Change in axial projection per unit traveled | $0.8$ |
| `startDistance2` | `dot(v0, v0)` | Squared distance from center to start | $(-4)^2+3^2=25$ |

The two negative signs have separate meanings. The start lies behind the plane through the center perpendicular to `axis`. It also lies four units before the perpendicular foot on the ray. The first sign describes which way the node faces. The second tells us which way to travel to reach the foot.

## Deriving the candidate distance

### 1. Write the center-to-ray vector at any distance

Traveling `t` units moves the start by $t\,\mathrm{rd}$. Subtract the center to measure the displacement from the light.

$$
\mathrm{offset}(t)=(\mathrm{ro}+t\,\mathrm{rd})-\mathrm{centroid}=\mathrm{v0}+t\,\mathrm{rd}
$$

The dot product with a unit axis gives the signed projection.

$$
\mathrm{projection}(t)=(\mathrm{v0}+t\,\mathrm{rd})\cdot\mathrm{axis}
$$

Distribute the dot product, then substitute the names from the table.

$$
\mathrm{projection}(t)=\mathrm{v0}\cdot\mathrm{axis}+t(\mathrm{rd}\cdot\mathrm{axis})=\mathrm{startAlongAxis}+t\,\mathrm{axisRayCos}
$$

### 2. Expand the distance

The dot product of a vector with itself gives its length squared.

$$
\mathrm{distanceSquared}(t)=(\mathrm{v0}+t\,\mathrm{rd})\cdot(\mathrm{v0}+t\,\mathrm{rd})
$$

Multiplying the two sums gives four terms.

$$
\mathrm{distanceSquared}(t)=\mathrm{v0}\cdot\mathrm{v0}+t(\mathrm{v0}\cdot\mathrm{rd})+t(\mathrm{rd}\cdot\mathrm{v0})+t^2(\mathrm{rd}\cdot\mathrm{rd})
$$

The two middle terms are equal. The last dot product is one because `rd` is normalized.

$$
\mathrm{distanceSquared}(t)=\mathrm{startDistance2}+2t\,\mathrm{startAlongRay}+t^2
$$

```cpp
float distanceSquared = startDistance2 + 2.0f * t * startAlongRay + t * t;
```

This expanded expression is useful for the derivation. The shader evaluates `dot(v, v)` on the actual offset at each candidate, avoiding the subtraction of large squared distances near the center.

Differentiate the constant, linear and quadratic terms.

$$
\mathrm{distanceSquared}'(t)=0+2\,\mathrm{startAlongRay}+2t
$$

Set this equal to zero and divide by two. The minimum on the infinite line occurs at $t=-\mathrm{startAlongRay}$. The closest point on our segment must also satisfy $0\le t\le\mathrm{tmax}$.

```cpp
float tClosest = clamp(dot(centroid - ro, rd), 0.0f, tmax);
```

This gives `tClosest = 4`. We still have to solve the angle problem.

### 3. Differentiate the alignment

Let `distance(t)` be the positive square root of `distanceSquared(t)`. The cosine between the light axis and the direction toward a ray point is

$$
\mathrm{directionCos}(t)=\frac{\mathrm{projection}(t)}{\mathrm{distance}(t)}
$$

The numerator varies at a constant rate.

$$
\mathrm{projection}'(t)=0+1\cdot\mathrm{axisRayCos}=\mathrm{axisRayCos}
$$

For the denominator, differentiate the square root using the chain rule. A square root has derivative $1/(2\sqrt{x})$, and its input changes at the rate we just calculated.

$$
\mathrm{distance}'(t)=\frac{\mathrm{distanceSquared}'(t)}{2\sqrt{\mathrm{distanceSquared}(t)}}=\frac{2\,\mathrm{startAlongRay}+2t}{2\,\mathrm{distance}(t)}=\frac{\mathrm{startAlongRay}+t}{\mathrm{distance}(t)}
$$

To see where the quotient rule comes from, write the division as multiplication by $\mathrm{distance}(t)^{-1}$. The derivative of the reciprocal is $-\mathrm{distance}'(t)/\mathrm{distance}(t)^2$. The product rule gives

$$
\mathrm{directionCos}'(t)=\frac{\mathrm{projection}'(t)}{\mathrm{distance}(t)}-\frac{\mathrm{projection}(t)\,\mathrm{distance}'(t)}{\mathrm{distance}(t)^2}
$$

Substitute both derivatives. The extra division by `distance(t)` in the second term raises its denominator to the third power.

$$
\mathrm{directionCos}'(t)=\frac{\mathrm{axisRayCos}}{\mathrm{distance}(t)}-\frac{\mathrm{projection}(t)(\mathrm{startAlongRay}+t)}{\mathrm{distance}(t)^3}
$$

Multiply the first fraction above and below by `distanceSquared(t)` to get a common denominator.

$$
\mathrm{directionCos}'(t)=\frac{\mathrm{axisRayCos}\,\mathrm{distanceSquared}(t)-\mathrm{projection}(t)(\mathrm{startAlongRay}+t)}{\mathrm{distance}(t)^3}
$$

**At the turning point the two rates cancel.** Moving along the ray still increases the projection in the drawing, but the distance is growing just fast enough to cancel that gain in alignment.

### 4. Solve for the turning point

Away from the center, the denominator is positive. The derivative vanishes when its numerator is zero. Move the subtracted term to the other side.

$$
\mathrm{axisRayCos}\,\mathrm{distanceSquared}(t)=\mathrm{projection}(t)(\mathrm{startAlongRay}+t)
$$

Substitute the two expressions from steps 1 and 2.

$$
\mathrm{axisRayCos}(\mathrm{startDistance2}+2t\,\mathrm{startAlongRay}+t^2)=(\mathrm{startAlongAxis}+t\,\mathrm{axisRayCos})(\mathrm{startAlongRay}+t)
$$

Expand each side separately so the cancellation is visible.

$$
\mathrm{left}=\mathrm{axisRayCos}\,\mathrm{startDistance2}+2t\,\mathrm{axisRayCos}\,\mathrm{startAlongRay}+t^2\,\mathrm{axisRayCos}
$$

$$
\mathrm{right}=\mathrm{startAlongAxis}\,\mathrm{startAlongRay}+t\,\mathrm{startAlongAxis}+t\,\mathrm{axisRayCos}\,\mathrm{startAlongRay}+t^2\,\mathrm{axisRayCos}
$$

Subtract $t^2\,\mathrm{axisRayCos}$ from both sides. Subtract one copy of $t\,\mathrm{axisRayCos}\,\mathrm{startAlongRay}$ from both sides, leaving one on the left.

$$
\mathrm{axisRayCos}\,\mathrm{startDistance2}+t\,\mathrm{axisRayCos}\,\mathrm{startAlongRay}=\mathrm{startAlongAxis}\,\mathrm{startAlongRay}+t\,\mathrm{startAlongAxis}
$$

Move the terms containing $t$ to the left and the constants to the right. Factor out $t$.

$$
t(\mathrm{axisRayCos}\,\mathrm{startAlongRay}-\mathrm{startAlongAxis})=\mathrm{startAlongAxis}\,\mathrm{startAlongRay}-\mathrm{axisRayCos}\,\mathrm{startDistance2}
$$

Divide by the coefficient of $t$ when it is nonzero. The result and its numerical substitution are

$$
\boxed{\mathrm{candidate}=\frac{\mathrm{startAlongAxis}\,\mathrm{startAlongRay}-\mathrm{axisRayCos}\,\mathrm{startDistance2}}{\mathrm{axisRayCos}\,\mathrm{startAlongRay}-\mathrm{startAlongAxis}}}
$$

$$
\mathrm{candidate}=\frac{(-1.4)(-4)-(0.8)(25)}{(0.8)(-4)-(-1.4)}=\frac{5.6-20}{-3.2+1.4}=\frac{-14.4}{-1.8}=8
$$

The units agree. A squared length divided by a length gives a distance along the ray.

### 5. Recover the simple triangle from the fraction

Why did the drawing give the same answer with $4+3\times0.8/0.6$? Start at the perpendicular foot on the **infinite line**. Clamping the foot too early would change this derivation.

$$
\mathrm{tFoot}=-\mathrm{startAlongRay},\qquad \mathrm{across}=\mathrm{v0}-\mathrm{startAlongRay}\,\mathrm{rd}
$$

The offset at the foot is perpendicular to `rd` because $\mathrm{across}\cdot\mathrm{rd}=\mathrm{startAlongRay}-\mathrm{startAlongRay}=0$. By the Pythagorean theorem,

$$
\mathrm{height}^2=\mathrm{startDistance2}-\mathrm{startAlongRay}^2
$$

Project the axis onto the unit vector from the center toward the foot.

$$
\mathrm{axisAcrossRay}=\frac{\mathrm{across}\cdot\mathrm{axis}}{\mathrm{height}}=\frac{\mathrm{startAlongAxis}-\mathrm{startAlongRay}\,\mathrm{axisRayCos}}{\mathrm{height}}
$$

Multiply the candidate fraction above and below by $-1$. Its denominator is now $\mathrm{height}\,\mathrm{axisAcrossRay}$. In the numerator replace `startDistance2` with $\mathrm{height}^2+\mathrm{startAlongRay}^2$.

$$
\mathrm{candidate}=\frac{\mathrm{axisRayCos}\,\mathrm{height}^2+\mathrm{axisRayCos}\,\mathrm{startAlongRay}^2-\mathrm{startAlongAxis}\,\mathrm{startAlongRay}}{\mathrm{height}\,\mathrm{axisAcrossRay}}
$$

Factor $-\mathrm{startAlongRay}$ from the last two terms. The expression in parentheses is exactly the denominator.

$$
\mathrm{candidate}=\frac{\mathrm{axisRayCos}\,\mathrm{height}^2-\mathrm{startAlongRay}(\mathrm{startAlongAxis}-\mathrm{startAlongRay}\,\mathrm{axisRayCos})}{\mathrm{height}\,\mathrm{axisAcrossRay}}
$$

Split the fraction and cancel the common factors.

$$
\mathrm{candidate}=\mathrm{tFoot}+\mathrm{height}\frac{\mathrm{axisRayCos}}{\mathrm{axisAcrossRay}}
$$

$$
\mathrm{candidate}=4+3\frac{0.8}{0.6}=8
$$

In 3D the axis may point out of the drawing. Its component perpendicular to the drawing has zero dot product with every center-to-ray vector. We can still use the same two in-plane components, even when the axis itself never intersects the ray.

### 6. Decide which face benefits

The numerator of the derivative is linear in $t$. Its slope is the shader variable `denominator`. A negative slope means the derivative crosses from positive to negative, giving a front maximum. A positive slope gives a front minimum, which is the back maximum because reversing the axis negates every cosine.

The shader therefore evaluates both endpoints and any interior candidate once. The largest cosine gives `cosFront` and the negative of the smallest gives `cosBack`. A two-sided node takes the larger of those two values. In our example the front gets 1 and the back gets 0.28 before angular expansion.

- If the denominator is zero there is no isolated turning point. The cosine is constant or monotone wherever the offset stays nonzero.
- If the candidate lies outside the segment, only the endpoints compete. Ending the example at `tmax = 6` would put the front maximum at 6.
- At the center the direction is undefined. `directionCos` uses 1 for a squared length at most $10^{-12}$. The sphere rule below also covers a segment passing through the center.

## The cosine rewrite, step by step

The previous section found a direction **from the center**. A cluster has some size, and its lights can face different directions. Before giving a node a low weight, give it credit for both effects.

![The tangent triangle gives sinU. The angle diagram separates the normal cone and apparent size from the remaining 45 degrees.](figures/light-tree-angles.svg)

Use a different example here so the remaining angle is positive. All angles in the picture are in degrees. The original shader used radians.

| Angle | What it measures | Example | What the shader has |
|---|---|---:|---|
| $\theta_{\min}$ | Smallest angle to the chosen axis over the segment | 80° | `cosThetaMin` |
| $\theta_o$ | How far normals in the bound can tilt from its axis | 20° | `cosTheta_o` |
| $\theta_u$ | Apparent half-angle of the bounding sphere from the closest point | 15° | `radius` and `dmin` |
| $\theta_e$ | How far light can emit beyond a possible normal | 50° | `cosTheta_e` |

The two allowances act in the most favorable direction. The normal can tilt 20° toward the ray. Viewing the edge of the cluster can account for another 15°. That leaves 45° for emission to cover. The 50° emission limit is a **cutoff**. We never subtract it from the remaining angle.

### 1. Write the calculation in angles

The original implementation made the test easy to read.

```cpp
float thetaMin = acosf(clamp(cosThetaMin, -1.f, 1.f));
float thetaVal = thetaMin - theta_o - theta_u;
if (thetaVal > theta_e) return 0.f;

float cosTerm = cosf(fmaxf(thetaVal, 0.f));
```

There are three outcomes. If the allowances already cover the angle, the result is 1. If the remaining angle exceeds the emission limit, the result is 0. In between, the weight follows the cosine of the remaining angle. The active code also clamps negative weights to zero.

$$
\mathrm{remaining}=\max(0,\theta_{\min}-\theta_o-\theta_u)
$$

$$
\mathrm{remaining}=\max(0,80^\circ-20^\circ-15^\circ)=45^\circ
$$

Since $45^\circ\le 50^\circ$, the answer is $\cos(45^\circ)\approx0.7071$. The rest of this section produces the same answer using the numbers already available in the shader.

### 2. Get the sine and cosine of each allowance

A unit vector at angle $\theta_o$ has coordinates $(\cos\theta_o,\sin\theta_o)$. Its squared length is one. Subtract $\cos^2\theta_o$ and take the nonnegative root because $0\le\theta_o\le\pi$.

$$
\sin^2\theta_o=1-\cos^2\theta_o,\qquad \mathrm{sinO}=\sqrt{\max(0,1-\mathrm{cosTheta\_o}^2)}
$$

In the left drawing, the radius to a tangent point is perpendicular to the line of sight. The radius is opposite $\theta_u$ and the distance to the center is the hypotenuse. Their ratio gives the sine directly. Since $0\le\theta_u\le\pi/2$, its cosine is nonnegative.

$$
\mathrm{sinU}=\min(1,\mathrm{radius}/\mathrm{dmin}),\qquad \mathrm{cosU}=\sqrt{\max(0,1-\mathrm{sinU}^2)}
$$

For 20° and 15° the two unit vectors have coordinates approximately $(0.939693,0.342020)$ and $(0.965926,0.258819)$. The shader's `SafeSqrt` keeps rounding near zero from making a negative radicand.

### 3. Add the two allowances with a rotation

Call the combined allowance `padding`. First consider $\theta_o+\theta_u\le\pi$. Imagine rotating the unit vector at $\theta_o$ forward by $\theta_u$.

- The horizontal unit vector $(1,0)$ rotates to $(\cos\theta_u,\sin\theta_u)$.
- The vertical unit vector $(0,1)$ must remain perpendicular and 90° farther around. Its rotated coordinates are $(-\sin\theta_u,\cos\theta_u)$.
- A vector at $\theta_o$ contains $\cos\theta_o$ horizontal units and $\sin\theta_o$ vertical units. Multiply the two rotated vectors by those amounts and add.

$$
(\mathrm{cosPadding},\mathrm{sinPadding})=\cos\theta_o(\cos\theta_u,\sin\theta_u)+\sin\theta_o(-\sin\theta_u,\cos\theta_u)
$$

Read the horizontal component, then the vertical component.

$$
\mathrm{cosPadding}=\cos\theta_o\cos\theta_u-\sin\theta_o\sin\theta_u
$$

$$
\mathrm{cosPadding}\approx0.939693(0.965926)-0.342020(0.258819)\approx0.819152
$$

$$
\mathrm{sinPadding}=\sin\theta_o\cos\theta_u+\cos\theta_o\sin\theta_u
$$

$$
\mathrm{sinPadding}\approx0.342020(0.965926)+0.939693(0.258819)\approx0.573576
$$

These are the coordinates of the ray at 35° in the right drawing. They can be reused for the front and the back.

### 4. Stop at a half-turn

The largest possible angle between two vectors is 180°. For instance, a 170° cone plus 30° of apparent size covers every direction. Letting the rotation continue to 200° would give the same cosine as 160°, accidentally excluding some directions again.

We want $\mathrm{padding}=\min(\pi,\theta_o+\theta_u)$. Move $\theta_u$ to the other side of the comparison.

$$
\theta_o+\theta_u\ge\pi\quad\Longleftrightarrow\quad\theta_o\ge\pi-\theta_u
$$

**Cosine decreases from 1 to −1 on this interval.** Applying it reverses the inequality. Reflecting a unit vector across the vertical axis changes the sign of its horizontal coordinate, so $\cos(\pi-\theta_u)=-\cos\theta_u$.

$$
\theta_o\ge\pi-\theta_u\quad\Longleftrightarrow\quad\cos\theta_o\le-\cos\theta_u
$$

This explains the `-cosU` comparison. At full coverage the coordinates must be $(-1,0)$. The sum can reach at most $3\pi/2$, so its sine is nonpositive after $\pi$. Clamping the sine below at zero handles that entire range. Once `cosPadding` is −1, every clamped input takes the full-weight branch.

```cpp
const float cosPadding = cosTheta_o <= -cosU ? -1.0f : cosTheta_o*cosU - sinO*sinU;
const float sinPadding = fmaxf(0.0f, sinO*cosU + cosTheta_o*sinU);
```

### 5. Subtract the allowance with a dot product

Let `cosine` be the input for the face being evaluated. First test whether the allowance is enough by itself. The comparison reverses again.

$$
\theta_{\min}\le\mathrm{padding}\quad\Longleftrightarrow\quad\mathrm{cosine}\ge\mathrm{cosPadding}
$$

If true, the remaining angle is zero, so return 1. This check matters. Simply taking $\cos(10^\circ-35^\circ)$ would give about 0.906 instead of 1.

Otherwise the remaining angle is positive. In the right drawing, the two rays at 80° and 35° bound the orange wedge. Their unit vectors are

$$
\mathrm{bestDirection}=(\mathrm{cosine},\sqrt{1-\mathrm{cosine}^2}),\qquad \mathrm{edgeDirection}=(\mathrm{cosPadding},\mathrm{sinPadding})
$$

Their dot product gives the cosine of the angle **between** them. Multiply corresponding coordinates and add.

$$
\mathrm{term}=\cos(\theta_{\min}-\mathrm{padding})=\mathrm{cosine}\,\mathrm{cosPadding}+\sqrt{1-\mathrm{cosine}^2}\,\mathrm{sinPadding}
$$

$$
\mathrm{term}\approx0.173648(0.819152)+0.984808(0.573576)\approx0.707107
$$

The plus sign comes from taking a dot product. The minus sign in step 3 came from rotating the vertical unit vector to the left.

### 6. Compare with the emission limit

Both the remaining angle and the emission limit are in $[0,\pi]$. Apply the same decreasing-cosine rule a third time.

$$
\mathrm{remaining}>\theta_e\quad\Longleftrightarrow\quad\mathrm{term}<\mathrm{cosTheta\_e}
$$

```cpp
return term < cosTheta_e ? 0.0f : fmaxf(term, 0.0f);
```

A strict comparison keeps a direction exactly on the cutoff. Holding the 35° allowance fixed gives these useful checks.

| Best angle | Emission limit | Remaining angle | Decision | Weight |
|---:|---:|---:|---|---:|
| 10° | 50° | 0° | Allowance covers it | 1 |
| 80° | 50° | 45° | $0.7071 \ge 0.6428$ | 0.7071 |
| 80° | 45° | 45° | Equal in exact arithmetic | 0.7071 |
| 80° | 40° | 45° | $0.7071 < 0.7660$ | 0 |

The rewrite removes the angle conversions from this part of traversal. It preserves the angular calculation in exact arithmetic with the same final nonnegative clamp. In floating point, $1-\cos^2\theta$ can lose precision close to the axis and comparisons at the cutoff can change by rounding. A performance claim needs a measurement of the actual kernel.

## What the bound can and cannot tell us

### A segment can cross the bounding sphere without crossing the light

The sphere uses the half-diagonal of the node's axis-aligned box. A 100-by-2 panel has a bounding radius of about 50. A segment running parallel to the panel 20 units above its center can enter that sphere and stay entirely in front of the panel.

When `insideSphere` is true, the code gives both axes a cosine of 1. This deliberately loose estimate keeps the node eligible when a direction from the center would be misleading. It can waste samples on the far side. The estimator uses the actual light geometry and sampled probability later. The sphere test concerns the ray segment and this one node. It says nothing about whether the light tree fits inside the fog box.

The direction calculation can also be skipped for a node whose normal cone covers the whole sphere, or a two-sided cone whose half-angle is at least 90°. Opposite hemispheres already cover every direction. This can happen for a merged group of lights as well as an individual omnidirectional emitter.

### One shared spotlight falloff

[`ConeShape::BoundAsLight`](../zenovis/xinxinoptix/Shape.h) stores the inner angle as $\theta_o$ and the width of the transition as $\theta_e$. The outer edge is their sum. The same rotation as in step 3 gives

$$
\mathrm{cosSupport}=\cos(\theta_o+\theta_e)=\cos\theta_o\cos\theta_e-\sin\theta_o\sqrt{1-\cos^2\theta_e}
$$

The original test was $\theta_o+\theta_e<\pi/2$. Both angles are nonnegative, so each must first be below $\pi/2$. That explains the positive checks for `cosTheta_o` and `cosTheta_e`. Their sum is then below $\pi$, where `cosSupport > 0` is exactly the remaining test. A zero-radius leaf satisfying these conditions uses the same falloff whichever angular calculation produced `cosThetaMin`.

```cpp
cosTerm = smoothstep(cosSupport, cosTheta_o, cosThetaMin);
```

The outer edge gives zero and the inner edge gives one. The interpolation happens in cosine space.

### Why a negative front cosine cannot discard every area light

The original leaf block coupled spotlight falloff with a back-face test.

```cpp
if (isLeaf()) {
    if (radius==0 && (theta_o+theta_e)<M_PI_2f) // spot light
        cosTerm = smoothstep(cosf(theta_o+theta_e), cosTheta_o, cosThetaMin);
    else if (radius>0 && theta_o==0 && bmax<0) // area light back
        cosTerm = 0.f;
}
```

Here `bmax` is the larger of the two endpoint cosines. When it is negative, both endpoints lie behind the **front** axis. A flat two-sided emitter can still light the entire segment from the back. An interpolated triangle normal can also tilt past its geometric plane. A packed node center and axis alone cannot settle these cases.

[`Light.h`](../zenovis/xinxinoptix/Light.h) clips a selected planar side using its oriented frame. It clips triangles against their plane only for flat, one-sided emitters. A two-sided triangle uses the full segment without a front/back draw.

## From a weight to a probability

The volume estimate is $\mathrm{phi}\,\mathrm{cosTerm}/\mathrm{dmin}$. Here `phi` is the power estimate of the node. The shader floors `dmin` at the bounding radius and $10^{-6}$ to avoid a singular weight. The $1/d$ behavior is useful along a ray. For example, integrating an inverse-square falloff along an infinite line at perpendicular distance $d>0$ gives $\int_{-\infty}^{\infty}1/(d^2+t^2)\,dt=\pi/d$. A finite fog segment, extinction, and visibility change the actual illumination.

[`LightTree.cpp`](../zenovis/xinxinoptix/LightTree.cpp) stores each subtree contiguously in preorder. If the left child contains three lights, it takes five slots, so a root at index 0 has children at 1 and 6. In general, a subtree with $n$ leaves has $n-1$ internal nodes. The right child starts at `nodeIndex + 2 * (mid - start)`. The two builders can fill those disjoint ranges in parallel.

| Index | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Entry | Root | Left group | Light A | Group B+C | Light B | Light C | Light D |

At each fork, `sample` computes both weights, chooses the left child with probability $\mathrm{leftWeight}/(\mathrm{leftWeight}+\mathrm{rightWeight})$, and remaps the random number into the chosen interval. If both weights vanish, selection fails. Multiplying the chosen probabilities gives `SelectedLight::prob`.

For a known light C, `PMF` looks up leaf 5 and uses the parent offset to find node 3. It checks that last branch first. From the root, 3 is less than 6, so descend left to 1. At node 1 the right child starts at 3, so descend right. Multiply the saved final probability last to preserve the sampler's floating-point order.

### Choosing a side after choosing the light

Two-sided rectangles and ellipses request a side draw for both `Diffuse` and `Direction` in fog. Traversal uses the stronger directional estimate to rank the light. At the selected leaf, `sampleVolumeSide` takes the front fraction of the two orientation weights, using one half when both are zero. It mixes in 10% fair roulette so each side keeps at least 5% probability despite errors in packed bounds.

$$
\mathrm{frontPMF}=0.05+0.90\frac{\mathrm{front}}{\mathrm{front}+\mathrm{back}}
$$

For front and back weights 0.75 and 0.25, the front probability is 0.725. A residual sample `u = 0.78` lands on the back. The signed `sidePMF` is $-0.275$ and the new residual is $(0.78-0.725)/0.275=0.2$. The sign of `sidePMF` selects the normal, and its magnitude enters the sampling probability once.

Within the local light tree the joint density for that choice is

$$
\mathrm{lightPMF}\times|\mathrm{sidePMF}|\times\mathrm{linePDF}
$$

`PMF` returns the first factor. [`DirectLighting`](../zenovis/xinxinoptix/Light.h) applies the other two. An empty clipped interval gives zero contribution. Retrying the other side without adjusting its probability would bias the result.
