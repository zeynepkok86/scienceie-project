## Hata türleri (test)

| Sistem | doğru | yanlış_tür | sınır_hatası | yanlış_pozitif | kaçırılan |
|---|---|---|---|---|---|
| gazetteer | 186 | 55 | 493 | 351 | 1338 |
| crf | 513 | 187 | 478 | 323 | 689 |
| bert_seed13 | 877 | 221 | 641 | 554 | 390 |
| scibert_seed42 | 914 | 221 | 677 | 716 | 304 |

Not: İlk dört sütun **tahmin** bazında (her tahmin tam olarak bir sütuna düşer; toplamları = tahmin sayısı), 'kaçırılan' ise **altın terim** bazında sayılır (hiçbir tahminle örtüşmeyen altın terimler). Bu nedenle satır toplamı test kümesindeki terim sayısına eşit değildir.

## Tam doğru (sınır+tür) duyarlılık: eğitimde görülen / görülmeyen terimler

| Sistem | görülen | görülmeyen |
|---|---:|---:|
| gazetteer | 0.674 | 0.007 |
| crf | 0.442 | 0.222 |
| bert_seed13 | 0.5 | 0.417 |
| scibert_seed42 | 0.531 | 0.433 |

(adet: {'görülmeyen': 1794, 'görülen': 258})

## Terim uzunluğuna (belirteç) göre duyarlılık

| Sistem | 1 | 2-3 | 4+ |
|---|---:|---:|---:|
| gazetteer | 0.191 | 0.054 | 0.014 |
| crf | 0.226 | 0.304 | 0.135 |
| bert_seed13 | 0.528 | 0.447 | 0.183 |
| scibert_seed42 | 0.531 | 0.475 | 0.2 |

(adet: {'4+': 355, '1': 655, '2-3': 1042})

## gazetteer: tür karışıklığı (altın->tahmin)

Material->Process: 17, Process->Material: 17, Process->Task: 12, Task->Process: 5, Task->Material: 3, Material->Task: 1

**yanlış_pozitif örnekleri**

- “algorithms” (Process)
- “reaction” (Process)
- “graph” (Material)
- “liposomes” (Material)
- “bulk” (Material)
- “particles” (Material)

**sınır_hatası örnekleri**

- altın “Al2O3 nanoparticles” (Material) / tahmin “nanoparticles” (Material)
- altın “waste glass cullet” (Material) / tahmin “glass” (Material)
- altın “electron imaging” (Task) / tahmin “imaging” (Process)
- altın “Darcy flow equation” (Process) / tahmin “flow equation” (Process)
- altın “mannan-conjugates MN–Ova and MN–Pap” (Material) / tahmin “MN” (Material)
- altın “Nanoparticle Tracking Analysis” (Process) / tahmin “Tracking” (Process)

**yanlış_tür örnekleri**

- “TEM” altın=Process tahmin=Material
- “GA” altın=Process tahmin=Material
- “conventional continuum fluid dynamics” altın=Process tahmin=Task
- “SPS” altın=Material tahmin=Process
- “Reynolds number” altın=Material tahmin=Process
- “nitrogen” altın=Process tahmin=Material

**kaçırılan örnekleri**

- “NS” (Process)
- “nodes” (Material)
- “virtual server” (Material)
- “bone” (Material)
- “properties of the connection between the two” (Material)
- “weighbridges” (Material)

## crf: tür karışıklığı (altın->tahmin)

Process->Material: 74, Material->Process: 59, Task->Process: 24, Process->Task: 20, Task->Material: 7, Material->Task: 3

**yanlış_pozitif örnekleri**

- “field-shaping patterns” (Process)
- “VS” (Process)
- “constrained region” (Material)
- “M0 type critical point with the lowest three dimensions” (Material)
- “solvent polarity” (Material)
- “(xT−x)2+z2+(xR−x)2+z2))|forallT,Rwhere HTR” (Process)

**sınır_hatası örnekleri**

- altın “anodizing coating without Al2O3 nanoparticles” (Material) / tahmin “wear process of uncoated AZ31 and anodizing coating” (Process)
- altın “waste glass cullet” (Material) / tahmin “glass cullet” (Material)
- altın “solve the Shallow Water Equations (SWEs)” (Task) / tahmin “Shallow Water Equations (SWEs” (Process)
- altın “electroencephalogram” (Process) / tahmin “neural potentials measured in the electroencephalogram” (Material)
- altın “HRSC” (Material) / tahmin “HRSC data reveals” (Material)
- altın “why ρ and ρΛ happen to be of the same order of magnitude precisely at this very moment” (Task) / tahmin “question why ρ and ρΛ” (Process)

**yanlış_tür örnekleri**

- “laser scanners” altın=Process tahmin=Material
- “VDATUM” altın=Process tahmin=Material
- “MIES” altın=Material tahmin=Process
- “pulsed array system” altın=Material tahmin=Process
- “higher solution polynomial orders” altın=Process tahmin=Task
- “Ga ion beam” altın=Process tahmin=Material

**kaçırılan örnekleri**

- “true surface” (Material)
- “vector of unknowns” (Material)
- “rendering” (Process)
- “A0 and Γ” (Process)
- “N2O emissions” (Material)
- “maceration of vegetable matte” (Task)

## bert_seed13: tür karışıklığı (altın->tahmin)

Material->Process: 81, Process->Material: 77, Task->Process: 33, Process->Task: 20, Task->Material: 5, Material->Task: 5

**yanlış_pozitif örnekleri**

- “work-hardening” (Process)
- “anti-symmetric” (Process)
- “constrained region” (Material)
- “angular” (Process)
- “overcalibration” (Process)
- “dynamic topology” (Process)

**sınır_hatası örnekleri**

- altın “unmilled and milled powders” (Material) / tahmin “unmilled and” (Material)
- altın “consider cosmological consequences of a conformal-invariant formulation of Einstein's General Relativity” (Task) / tahmin “formulation” (Process)
- altın “volume imaging” (Task) / tahmin “volume” (Process)
- altın “electron–neutrino scattering” (Process) / tahmin “electron–” (Material)
- altın “cochlear implant” (Process) / tahmin “implant” (Process)
- altın “optical constants/dielectric” (Process) / tahmin “optical constants/dielectric functions” (Task)

**yanlış_tür örnekleri**

- “vacuum” altın=Process tahmin=Material
- “TOODY” altın=Process tahmin=Material
- “Pig” altın=Process tahmin=Material
- “graphical microsimulation” altın=Process tahmin=Task
- “LBB” altın=Material tahmin=Process
- “transmission electron microscopy” altın=Material tahmin=Process

**kaçırılan örnekleri**

- “dependence on the relative velocity” (Process)
- “browse a class of materials with a desired property” (Process)
- “drivers” (Material)
- “visualisation of structures” (Task)
- “Inequality” (Process)
- “homogeneous solution” (Material)

## scibert_seed42: tür karışıklığı (altın->tahmin)

Material->Process: 71, Process->Material: 60, Process->Task: 42, Task->Process: 29, Material->Task: 11, Task->Material: 8

**yanlış_pozitif örnekleri**

- “magnetic moment” (Task)
- “rotated basis” (Process)
- “approximated” (Process)
- “oxide coating” (Material)
- “magnetic moments” (Task)
- “grain” (Material)

**sınır_hatası örnekleri**

- altın “dip-coating” (Process) / tahmin “dip-coating process” (Process)
- altın “effective magnitude–redshift relation” (Process) / tahmin “effective” (Process)
- altın “incorporating statistical information” (Process) / tahmin “statistical information” (Process)
- altın “relation between the hit position and the drift time” (Process) / tahmin “drift” (Process)
- altın “bleaching agent” (Material) / tahmin “bleaching” (Process)
- altın “anodizing coating without Al2O3 nanoparticles” (Material) / tahmin “Al2O3 nanoparticles” (Material)

**yanlış_tür örnekleri**

- “partial restoration of chiral symmetry” altın=Task tahmin=Process
- “resolve the velocity and shear-stress profiles” altın=Process tahmin=Task
- “atomizer” altın=Process tahmin=Material
- “linear interpolation” altın=Task tahmin=Process
- “2-norm” altın=Material tahmin=Process
- “electron imaging” altın=Task tahmin=Process

**kaçırılan örnekleri**

- “US” (Process)
- “performance potential” (Material)
- “Schmidt number” (Material)
- “occasional cross-sections” (Material)
- “parametrise the boundary of the region” (Process)
- “single visualization” (Process)
