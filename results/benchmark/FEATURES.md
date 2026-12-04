# Sequence feature sets

All features use isolated CBM sequences. No structure, surface,
alignment or database-derived features are used.

The benchmark evaluates all fifteen non-empty combinations of four feature sets.

## Feature sets

| Feature set | features | definition |
|---|---:|---|
| `aac` | 21 | 20 standard amino-acid fractions and the natural logarithm of CBM length |
| `phys` | 15 | 13 ProteinAnalysis features and two aromatic-gap summaries |
| `class` | 6 | Fractions over six residue classes |
| `pair` | 36 | Frequencies of 36 ordered adjacent residue-class pairs |

## Combinations

| set | features |
|---|---:|
| `aac` | 21 |
| `phys` | 15 |
| `class` | 6 |
| `pair` | 36 |
| `aac+phys` | 36 |
| `aac+class` | 27 |
| `aac+pair` | 57 |
| `phys+class` | 21 |
| `phys+pair` | 51 |
| `class+pair` | 42 |
| `aac+phys+class` | 42 |
| `aac+phys+pair` | 72 |
| `aac+class+pair` | 63 |
| `phys+class+pair` | 57 |
| `aac+phys+class+pair` | 78 |

## Physicochemical features

The first thirteen features use Biopython ProteinAnalysis:

- `molecular_weight`
- `aromaticity`
- `instability_index`
- `isoelectric_point`
- `gravy`
- `flexibility_mean`
- `flexibility_sd`
- `helix_fraction`
- `turn_fraction`
- `sheet_fraction`
- `charge_at_pH5`
- `charge_at_pH7`
- `charge_at_pH9`

Two additional summaries use gaps between successive F, W and Y residues:

- `aromatic_gap_mean`
- `aromatic_gap_sd`

Gap summaries are zero when fewer than two aromatic residues are present.
Feature relationships with composition and length can produce redundancy;
including a feature does not establish independent biological information.

## Reduced alphabet

| class | glyph | residues |
|---|---|---|
| apolar | `H` | A C I L M V |
| polar | `P` | N Q S T |
| positive | `+` | H K R |
| negative | `-` | D E |
| aromatic | `R` | F W Y |
| glycine / proline | `S` | G P |

Class fractions can be reconstructed by summing amino-acid fractions.
Pair frequencies divide ordered adjacent-pair counts by CBM length minus one.
Using six classes gives 36 pair features instead of 400 amino-acid pairs.
Pair features encode local order; aromatic-gap summaries also capture spacing.

## Interpretation

Matched benchmark comparisons estimate descriptive performance differences
when a feature set is added for the same classifier architecture and polymer. The seven non-empty
contexts for each addition are averaged in the marginal comparison.
These comparisons do not establish feature-set equivalence or causal effects.
