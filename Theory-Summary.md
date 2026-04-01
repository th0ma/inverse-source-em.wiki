## Theory Summary

This summary is based on the theoretical formulation presented in: **N. Pallikarakis, A. Kalogeropoulos, N. Tsitsas**, _Exploring the inverse line-source scattering problem in dielectric cylinders with deep neural networks_, Physica Scripta 99 (2024) 116013. DOI: 10.1088/1402-4896/ad852c

### 1. Formulation of the direct problem

A circular cylinder of radius $a$, infinite along the $z$-axis, consists of a magnetodielectric material with relative real dielectric permittivity $\epsilon_1$ and relative real magnetic permeability $\mu_1$. The cylinder has a cross section $D$ on the $xy$-plane and lies in vacuum characterized by real wavenumber $k_0$, permittivity $\epsilon_0$, and permeability $\mu_0$.
There exist $N$, infinite along $z$, internal line sourses that radiate *individual E*-polarized primary fields of the form $\mathbf{E}_j^{pr}\left(\mathbf{r}\right)=\hat{\mathbf{z}}E_j^{pr}\left(\mathbf{r}\right)$, for $j=1,\dots,N$. Assuming and suppressing an $e^{-i\omega t}$ harmonic time dependence, where $\omega$ is the angular frequency, these fields are given by

$$
E^{\text{pri}}_j(\mathbf{r})=
A I_j H_0^{(1)}\left(k_1 |\mathbf{r} - \mathbf{r}_j|\right),\quad\mathbf{r}\ne\mathbf{r}_j,
$$

with $\mathbf{r}=\left(\rho,\phi\right)$ and $\mathbf{r}_j=\left(\rho_j,\phi_j\right)$ the observation vector and the *j*-th source's position vector in polar coordinates, $H_0\equiv H_0^{(1)}$ the 0th order cylindrical Hankel function of the first kind, $I_j$ the current filament (strength) of each line source, $k_1=k_0\eta$ is the real wavenumber of the cylinder (with $\eta$ its refractive index) and $A=−\omega\mu_0\mu_1/4$. A shematic example with $N=2$ internal sources is shown in the bellow figure, illustrating the infinite cylinder and its corresponding cross section.


<img width="401" height="417" alt="fig.1" src="https://github.com/user-attachments/assets/cef2132e-4e42-452f-9900-c96a0b55619b" />

<img width="426" height="428" alt="fig.2" src="https://github.com/user-attachments/assets/5c89538a-5f8a-419f-9539-ef01179a0991" />


The cylinder perturbs the primary fields generating the overall external field $E_0$ (for $\rho>a$) and the overall field $E_1$(for $\rho<a$), given by

$$
E_1(\mathbf{r})=E^{\text{sec}}(\mathbf{r})+E^{\text{pr}}(\mathbf{r}),
\quad\mathbf{r}\in D\setminus\\{\mathbf{r}_j|j=1,\dots,N\\}
$$

Here, $E^{\text{sec}}$ is the overall secondary field in $D$ and $E^{\text{pr}}$ the overall primary field, given repectively by

$$
E^{\text{sec}}(\mathbf{r})=\sum_{j=1}^N E_j^{\text{sec}}(\mathbf{r}),\quad\mathbf{r}\in D,
$$

$$
E^{\text{pr}}(\mathbf{r})=\sum_{j=1}^N E_j^{\text{pr}}(\mathbf{r}),\quad\mathbf{r}\ne\mathbf{r}_j,
$$

with $E_j^{\text{sec}}$ the secondary field in $D$ due to the perturbation of the primary filed $E_j^{\text{pr}}$ by the cylinder.
The considered boundary value problem consists in determining the overall electric field functions $E_j^{\text{sec}}\in\mathcal{C}^2(D)\cap\mathcal{C}^1(\overline{D})$ and $E_0\in\mathcal{C}^2(\mathbb{R}^2\setminus\overline{D})\cap\mathcal{C}^1(\mathbb{R}^2\setminus D)$. These fields satisfy the following scalar Helmholtz equations.

$$
\mathrm{\nabla}^2E_0\left(\mathbf{r}\right)+k_0^2E_0\left(\mathbf{r}\right)=0,\quad\rho>a
$$

$$
\mathrm{\nabla}^2E^{\mathrm{sec}}\left(\mathbf{r}\right)+k_1^2E^{\mathrm{sec}}\left(\mathbf{r}\right)=0,\quad\le\rho<a
$$

as well as the transmission boundary conditions

$$
E_0\left(\mathbf{r}\right)-E^{\mathrm{sec}}\left(\mathbf{r}\right)=E^{\mathrm{pr}}\left(\mathbf{r}\right),\quad\rho=a
$$

$$
\frac{\partial E_0\left(\mathbf{r}\right)}{\partial\rho}-\frac{1}{\mu_1}\frac{\partial E^{\mathrm{sec}}\left(\mathbf{r}\right)}{\partial\rho}=\frac{1}{\mu_1}\frac{\partial E^{\mathrm{pr}}\left(\mathbf{r}\right)}{\partial\rho},\quad\rho=a
$$

Moreover, the overall external field $E_0$ satisfies the 2-D Sommerfeld radiation condition

$$
\lim_{\rho\rightarrow\infty}{\sqrt\rho}\left(\frac{\partial E_0\left(\mathbf{r}\right)}{\partial\rho}-ik_0E_0\left(\mathbf{r}\right)\right)=0
$$

uniformly over all directions $\hat{\mathbf{r}}=\mathbf{r}/\rho$.

### 2. Exact solution of the direct problem
For the solution of the direct scattering problem, we apply an overall superposition method. In particular, we define the following 2D *observation functions*

$$
\mathcal{J}_n\left(\rho,\phi\right)=e^{in\phi}J_n\left(k_1\rho\right),\quad \mathcal{H}_{n,q}\left(\rho,\phi\right)=e^{in\phi}H_n\left(k_q\rho\right)
$$

with $J_n$ and $H_n$ denoting the $n$-th order cylindrical Bessel and first kind Hankel functions, while $q\in\{0,1\}$. Furthermore, we define the *excitation operator* as follows:

$$
\mathcal{G}_n\left(x_n\right)=\sum_{j=1}^{N}I_j e^{-in\phi_j}x_{n,j}
$$

where $\mathbf{x}_n=\left(x_{n,1},x_{n,2},\cdots,x_{n,N}\right)\in\mathbb{C}^N$. By means of the excitation operator and the observation functions, the overall electric field $E_0$, and the overall secondary electric field $E^\text{sec}$, respectively, take the form

$$
E_0\left(\rho,\phi\right)=A\sum_{n=-\infty}^{+\infty}\mathcal{G}_n\left(\mathbf{a}_n\right)\mathcal{H}_{n,0}\left(\rho,\phi\right),
$$

$$
E^\text{sec}\left(\rho,\phi\right)=A\sum_{n=-\infty}^{+\infty}\mathcal{G}_n\left(\mathbf{b}_n\right)\mathcal{J}_n\left(\rho,\phi\right),
$$

where

$$
\mathbf{a}_n=\left(a_{n,1},\ldots,a_{n,N}\right),\quad\mathbf{b}_n=\left(b_{n,1},\ldots,b_{n,N}\right)
$$

are the vectors with components the unknown coefficients of the individual fields corresponding to each line source. On the other hand, the known overall primary field is given by

$$
E^{\text{Pr}}\left(\rho,\phi\right)=A\sum_{n=-\infty}^{+\infty}\mathcal{G}_\mathbf{n}\left(d_n\right)\mathcal{H}_{n,1}\left(\rho,\phi\right),\quad\rho>\max\{\rho_j:j=1,\dots,N\}
$$
with

$$
\mathbf{d}_n=\left(J_n\left(k_1\rho_1\right),\dots,J_n\left(k_1\rho_N\right)\right)
$$

Imposing the transmission boundary conditions on $\rho=a$, we arrive at

$$
\mathcal{G}_n\left(\mathbf{a}_n\right)=-\frac{2i}{k_0 a\pi} \frac{\mathcal{G}_n\left(\mathbf{d}_n\right)}{\eta J_n^\prime\left(k_1 a\right)H_n\left(k_0 a\right)-\mu_1 H_n^\prime\left(k_0 a\right)J_n\left(k_1 a\right)},
$$

where the prime denotes differentiation with respect to the entire argument. Thus, the external field $E_0$ is determined. The coefficients $a_{n,j}$ of the individual fields are given by substituting the vector $\mathbf{d}_n$ in the above formula with the vector $\tilde{\mathbf{d}}_{n,j}$ given by

$$
\tilde{d}_{n,j}=\left(0,\dots,0,\frac{e^{in\phi_j}}{I_j}J_n\left(k_1\rho_j\right),0,\dots,0\right)
$$

Using the surface tangential electric and magnetic fields, respectively, given by

$$
E^{\text{surf}}\left(\phi\right)=E_0\left(a,\phi\right)=A\sum_{n=-\infty}^{+\infty}\mathcal{G}_n\left(a_n\right)\mathcal{H}_{n,0}\left(a,\phi\right)
$$

$$
H^{\text{surf}}\left(\phi\right)=\frac{1}{\mu_0}\frac{\partial E_0\left(\mathbf{\rho},\phi\right)}{\partial\rho} \bigg|_{\rho=a} = \frac{A}{\mu_0}\sum_{n=-\infty}^{+\infty}{\mathcal{G}_n\left(\mathbf{a}_n\right)\frac{\partial\mathcal{H}_{n,0}\left(\rho,\phi\right)}{\partial\rho}} \bigg|_{\rho=a}
$$

we, finally, arrive at the following formulas

$$
E^{\text{surf}}\left(\phi\right) = A \sum_{j=1}^{N} \sum_{n=-\infty}^{+\infty} I_j a_{n,j} H_n\left(k_0 a\right) e^{in\left(\phi-\phi_j\right)}
$$

$$
H^{\text{surf}} \left(\phi\right) = \frac{A}{\mu_0} \sum_{j=1}^{N} \sum_{n=-\infty}^{+\infty} I_j a_{n,j} H_n^\prime \left(k_0 a\right)e^{in\left(\phi-\phi_j\right)}
$$

where

$$
a_{n,j} = -\frac{2i}{k_0 a\pi} \frac{J_n\left(k_1\rho_j\right)} {\eta J_n^\prime\left(k_1 a\right) H_n\left(k_0 a\right)-\mu_1 H_n^\prime\left(k_0 a\right)J_n\left(k_1 a\right)}.
$$

The inverse problem is driven exclusively by boundary measurements: the surface fields $E_\text{surf}(\theta)$ and $H_\text{surf}(\theta)$, sampled at prescribed observation angles (see figure bellow). These samples constitute the complete input to the classification stage and to the subsequent regression models.

<img width="690" height="430" alt="Picture3" src="https://github.com/user-attachments/assets/6a086f48-61e2-4fa3-9778-19cd75a99957" />

### 3. The inverse problem solved in this project
In this project we solve a **two‑stage inverse problem**:

**Stage 1 — Classification**

Input: $\left(E_\text{surf}\left(\theta\right),H_\text{surf}\left(\theta\right)\right)$

Output: $N\in\{1,2,3,4,5\}$

Goal: determine **how many sources** exist inside the cylinder. This step is essential because the regression models depend on N.

**Stage 2 — Regression Problems I, II, III**

Once N is known, the corresponding regression model is used.

- **Regression I (1 source)**

	- Estimate: $\quad\left(\rho_1,\phi_1,I_1\right)$

- **Regression II (2 sources)**

	- Estimate: $\quad\left(\rho_1,\phi_1,I_1\right),\quad\left(\rho_2,\phi_2,I_2\right)$

- **Regression III (3 sources)**

	- Estimate: $\quad\left(\rho_j,\phi_j,I_j\right),\quad j=1,2,3$

Each regression model is trained separately, with its own dataset and evaluation suite.


### Summary
The forward scattering problem is solved **exactly** using a Fourier–Bessel expansion and boundary conditions.
    
-   This yields the surface fields $E_\text{surf}$ and $H_\text{surf}$.
-   These fields are the **only measurements** available.
-   A classifier determines the number of sources.
-   Three regression pipelines estimate the **positions** and **strengths** of the sources.
-   Together, they form a complete machine‑learning solution to the inverse line‑source scattering problem.
