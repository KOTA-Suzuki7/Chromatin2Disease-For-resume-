# Can local chromatin contacts reveal CTCF depletion?

**Kota Suzuki · Stanford CS224W**

## Biological question

Two segments of DNA can lie far apart along a chromosome and come close together when it folds. CTCF helps organize those loops. Hafner and colleagues imaged DNA segments in mouse embryonic stem cells with and without auxin-induced CTCF depletion. I asked how reliably a classifier could identify treatment from groups of chromosome 6 traces, and how much of its apparent signal could come from what the microscope detected. [Source study](https://doi.org/10.1016/j.molcel.2023.04.008)

## A control for missing measurements

The experiment targeted 73 loci around the Hoxa region. I retained 11,488 traces with at least 37 detected loci. Before matching, I split the traces by condition and acquisition run into 8,041 training, 1,723 validation and 1,724 test traces. The three run groups span two biological replicates.

A preliminary classifier given only the identities of visible loci scored **19/22** on a fixed validation grouping. For a controlled comparison, I paired each retained untreated trace with a depleted trace from the same run and kept only the loci observed in both. Matching was performed separately in each partition. The assignment maximized the number of pairs sharing at least 37 loci, then maximized total overlap. Each treatment bag and its untreated counterpart therefore had the same collection of visibility patterns. On these same traces and bags after matching, the visibility-only classifier scored **11/22**.

This design uses known condition labels to construct matched groups. It measures how well folding distinguishes two experimentally controlled populations. Applying it prospectively to an unlabeled sample would require a way to standardize visibility without knowing treatment.

## From a trace to a prediction

Each trace became a graph. Two loci formed a contact when they were nonadjacent along the genome and their measured 3D separation was below 238 in the deposited coordinates. I used the study’s nanometer interpretation of the numerical scale, although the table headers say “micron.” The model received binary contacts and learned the identity of each contacting locus pair. The paper’s annotations of CTCF sites and loop boundaries were excluded from the inputs.

One pairwise message-passing layer learned a 16-dimensional state for each ordered locus pair. Its inputs captured the pair’s relation (self, contact or other), the identity of a contacting pair, and two-step paths through other observed loci. A linear readout of the mean pair state gave each trace a score. In evaluation mode, that score can be decomposed exactly into a bias and signed contributions from the pairs. Their signs describe how the model scored a trace. A causal interpretation would require a separate experiment.

I trained on same-condition, same-run bags of 10 traces using binary cross-entropy on the mean trace score. The ensemble averaged logits from three initializations. Epoch selection and cutoff selection used separate subsets of the training data. I chose 50 traces as the headline evaluation size using development results and fixed the ensemble, threshold and grouping before this model’s test evaluation. Two preliminary models had previously been evaluated on the same test split.

## Results

| Evaluation | Traces per prediction | Correct / total | Accuracy | AUROC |
| --- | ---: | ---: | ---: | ---: |
| Held-out traces from represented runs | 10 | 98/128 | 76.6% | 0.868 |
| Held-out traces from represented runs, headline | 50 | 20/22 | 90.9% | 0.992 |
| Development, run 1 held out | 50 | 31/42 | 73.8% | 0.946 |
| Development, run 2 held out | 50 | 74/90 | 82.2% | 0.997 |
| Development, run 3 held out | 50 | 10/20 | 50.0% | 0.900 |

The headline model correctly classified 10 of 11 bags in each condition. Aggregating more traces improved discrimination, while reducing the number of disjoint predictions available for evaluation. Different bag sizes reuse traces. Each transfer model learned its cutoff using only the other runs. On run 3 the ranking still separated many untreated and depleted bags, yet the cutoff classified every bag as untreated. These results support discrimination within the represented experiments and leave open how reliably a fixed threshold transfers to a new acquisition. [Aggregate metrics across bag sizes](results/reference.json)
