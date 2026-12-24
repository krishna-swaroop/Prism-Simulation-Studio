# AC PDN Impedance Analysis — Literature Note

A survey of published ways to compute the impedance of a board's power
network. What the engine does is in `sim-adr-0027` and `ac-cell-modelling.md`.
Citations marked *unverified* could not be confirmed against a primary source.

## Problem statement

Compute the frequency-domain impedance (Z, or S) that each device's power pins
see, looking into the board power delivery network (PDN). Compare it against a
target impedance profile. The PDN is made of:

- plane pairs (cavities) formed by adjacent power and reference layers;
- vias, which connect cavities and attach components;
- decoupling capacitors with their mounting loops;
- the VRM;
- optionally, package and die models.

## Method families

### 1. Analytical cavity (resonator) model

Treat a power/reference plane pair as a parallel-plate resonator with
magnetic-wall (open) edges. Port-to-port impedance is a double modal sum, and
resonances fall at

```
f_mn = c / (2·√εr) · √((m/a)² + (n/b)²)
```

- Fast, and gives physical insight.
- Exact only for rectangular and circular shapes.
- Underpins most of the physics-based circuit models below.

References: University of Missouri-Rolla cavity-resonance work, e.g.
[EMCS00-077](https://cecas.clemson.edu/cvel/pdf/EMCS00-077.pdf);
[plane-pair modeling dissertation (Arizona, 2006)](https://repository.arizona.edu/handle/10150/195454?show=full).
*Unverified:* Lei, Techentin, Gilbert, "High-frequency characterization of
power/ground-plane structures" (IEEE MTT, 1999).

### 2. Cell / unit-cell (distributed RLGC) methods

Discretise each plane pair into cells. Each cell becomes a small circuit:

- series L for spreading inductance;
- series R for conductor loss, including skin effect;
- shunt C for inter-plane capacitance;
- shunt G for dielectric loss.

The resulting mesh is solved as a circuit, either directly or through
transmission-matrix reduction. This handles arbitrary outlines, split planes
and cutouts. Multilayer variants couple plane pairs through vias and apertures.

- Rule of thumb: cell size ≤ λ/20 at the highest frequency of interest.
- Square-grid finite-difference forms are simple but rigid. Triangular and
  finite-element forms follow complex outlines better.

References:
- Kim & Swaminathan, transmission-matrix method:
  [irregular planes, 2001](https://pure.psu.edu/en/publications/modeling-of-irregular-shaped-power-distribution-planes-using-tran/);
  [multilayer planes with vias, 2002](https://pure.psu.edu/en/publications/modeling-of-multilayered-power-distribution-planes-using-transmis/);
  [J. Kim PhD thesis, Georgia Tech, 2002](https://epsilon.ece.gatech.edu/Members/Graduated_students/Dr.%20Joongho%20Kim/Thesis/Thesis.PDF).
- Multilayer FDM / FEM / triangular-element comparison:
  [Choi & Swaminathan review](https://pure.psu.edu/en/publications/modeling-methods-for-powerground-plane-structures-in-electronic-p/);
  [J. Choi PhD thesis](https://epsilon.ece.gatech.edu/Members/Graduated_students/Dr.%20Jinseong%20Choi/Thesis/JC_dissertation_PhD.PDF);
  [multilayer FEM patent US8219377](https://patents.google.com/patent/US8219377).
- Unit-cell grid with dense via holes:
  [KAIST, IEEE Trans. Adv. Packaging](https://koasas.kaist.ac.kr/handle/10203/16969?mode=full).

### 3. Contour-integral / boundary methods

Discretise only the plane boundary and the via-port perimeters (a 2-D boundary
integral).

- Efficient for arbitrary shapes, and produces field information.
- Cost grows quickly with the number of via ports. Analytical circular-port
  solutions mitigate this.
- A 2022 extension computes DC resistance with the same contour formulation,
  giving a single DC-to-AC impedance sweep.

References:
[contour integral method (NSF PAR)](https://par.nsf.gov/servlets/purl/10392675);
[TUHH dissertation](https://tore.tuhh.de/bitstreams/a0e3768b-0f4e-40a5-a212-0fc2ac088378/download);
[special session on CIM for power integrity](https://orion.tec.ac.cr/en/publications/special-session-on-power-integrity-techniques-contour-integral-me/).

### 4. Physics-based via and cavity circuit models

Derive compact circuit models from the cavity model:

- each via is an inductance (barrel plus via-to-plane coupling);
- each cavity contributes plane capacitance and spreading inductance;
- decap mounting loops add their own inductance.

Combining these layer by layer gives a SPICE-ready multilayer PDN model. It
also attributes inductance to mid-frequency (board) and high-frequency
(package/die) parts.

References:
[Modeling Multilayer PDN by Systematically Incorporating Via and Cavity Models](https://scholarsmine.mst.edu/ele_comeng_facwork/6303);
[equivalent circuit model for power bus design with via arrays](https://scholarworks.unist.ac.kr/handle/201301/21188?mode=full);
[Zhao, MS thesis](https://scholarsmine.mst.edu/masters_theses/7670);
[MST dissertation](https://scholarsmine.mst.edu/doctoral_dissertations/2002);
[TUHH power/ground plane notes](https://tet.tuhh.de/wordpress/wp-content/uploads/2024/06/pwr_gnd_plane_pcb_22_11_2023.pdf).

### 5. PEEC (partial element equivalent circuit)

Partial inductances and capacitances come from a quasi-static integral-equation
solution, which yields an RLC circuit. Useful for decap mounting loops and the
inductance of irregular planes. Retarded PEEC (rPEEC) extends it to full-wave
accuracy.

References:
[Equivalent circuit models for three-dimensional multiconductor systems (1974)](https://researcher.ibm.com/publications/equivalent-circuit-models-for-three-dimensional-multiconductor-systems);
the author is A. E. Ruehli from memory, as the indexed metadata is garbled;
[circuit-oriented EM solutions in time and frequency domain](https://researcher.ibm.com/publications/circuit-oriented-electromagnetic-solutions-in-the-time-and-frequency-domain).

## Supporting models

### Dielectric: wideband Debye (Djordjevic-Sarkar)

- Causal (Kramers-Kronig consistent).
- Fitted from εr and tanδ at a single frequency plus a band, with a nearly
  constant loss tangent over that band.
- Required for causal time-domain results and for accurate wideband cavity
  losses.

Reference: Djordjevic, Biljić, Likar-Smiljanić, Sarkar, "Wideband
frequency-domain characterization of FR-4 and time-domain causality," IEEE
Trans. EMC 43(4), 2001. The model details above come from secondary sources.

Open-source implementations:
[KiCad](https://docs.kicad.org/doxygen/classDIELECTRIC__DJORDJEVIC__SARKAR.html);
[openEMS](https://openems.readthedocs.io/en/latest/concepts/dispersive.html);
scikit-rf (Svensson-Djordjevic).

### Macromodels: vector fitting

Turns impedance or S-parameter data into stable rational models. Passivity can
be enforced as a final step. Used to:

- fit decap and VRM data;
- compress an extracted PDN for time-domain use or cascading.

References:
Gustavsen & Semlyen, IEEE Trans. Power Delivery 14(3), 1999,
[paper](https://www.sintef.no/globalassets/project/vectfit/vf_paper.pdf);
[scikit-rf implementation](https://scikit-rf-official.readthedocs.io/en/stable/tutorials/VectorFitting.html).

## Design methodology: target impedance

- Target impedance: `Z_T = V · ripple / I_max`, defined over a band set by
  clock rates and edge content (`f ≈ 0.35 / t_rise`).
- Select decaps by C, ESR, ESL and mounting inductance. At a given frequency,
  `N ≈ ESR / Z_T` parallel parts are needed.
- Simulate, then check the transfer impedance at each node against `Z_T`.
  Iterate on selection and placement.
- Modern parts also need package inductance and on-die capacitance.

References:
L. D. Smith et al. patents
[US6532439](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6532439)
and [US6789241](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6789241);
L. D. Smith & E. Bogatin,
[*Principles of Power Integrity for PDN Design*](https://www.informit.com/store/principles-of-power-integrity-for-pdn-design-simplified-9780132735599)
(Pearson, 2017).

## A literature-based engine pipeline

1. Pair adjacent power/reference layers into cavities. Each cavity gets its
   conductor regions per net and the dielectric between them.
2. Mesh each cavity into cells, refining adaptively near vias, ports and
   edges. Fill holes and drop tiny features below a threshold.
3. Assign each cell its R, L, C and G. Use the wideband Debye dielectric model
   and conductor resistance with skin effect, and optionally surface roughness.
4. Add vias as inductive links between cavities. Attach decap branches (RLC,
   SPICE or Touchstone, plus mounting inductance) and the VRM model at their
   pins.
5. At each frequency, assemble the sparse admittance matrix and solve it with a
   direct solver. Reduce the result to the observation ports.
6. Emit Z/S Touchstone. Optionally vector-fit the result for time-domain use.
   Check it against the target impedance.
