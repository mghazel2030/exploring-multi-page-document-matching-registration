# Document Matching, Registration and OCR Text Extraction

**ORB · SIFT · SURF | Self-learning tutorial and independent GenAIz portfolio POC**

Author: M. Ghazel | Revised edition | 08 December 2026

## Motivation and scope

The GenAIz AI Developer, Computer Vision and Text role calls for robust matching of imperfect scans, document registration, OCR, global assignment and reliable evaluation. This independent project demonstrates classical feature-based approaches on synthetic forms. It is not an employer product or a production validation.

## Quick start

```bash
conda create -n document-cv python=3.11 -y
conda activate document-cv
python -m pip install -r requirements.txt
tesseract --version
jupyter lab
```

Install the Tesseract executable and English language data separately. Open `document_registration_matching_ocr_text_extraction.ipynb` from the repository root and run all cells. The final benchmark uses supplied measured CSVs by default; set `RERUN = True` to recompute them. SURF is skipped unless a compatible nonfree-enabled OpenCV build is installed. Do not install competing OpenCV wheels together.

## Dataset and benchmark

| Template | Scans |
|---|---:|
| Patient Intake | 10 |
| Quality Control | 10 |
| Safety Review | 10 |
| Batch Release | 10 |
| Equipment Log | 10 |
| Total | 50 |

![Five canonical templates](outputs/catalog.png)

**Figure 1.** Blank canonical forms.

![Fifty degraded scans](outputs/scan_gallery.png)

**Figure 2.** Filled synthetic scans with rotation, perspective, noise, blur and illumination changes. The manifest stores the inverse geometry and reference text for evaluation only.

```mermaid
flowchart TD
 A[Scan and five templates] --> B[Independent ORB SIFT or SURF detector]
 B --> C[KNN and ratio test]
 C --> D[RANSAC scan to template homography]
 D --> E[Select highest inlier count]
 E --> F[Warp and OCR]
 F --> G[Evaluate against ground truth]
```

The original tutorial uses one representative scan; the final benchmark evaluates 250 candidate pairs per available method. The tutorial detector settings differ from the full benchmark (1200 features for ORB and SIFT). Do not directly compare their inlier counts.

| Metric | ORB | SIFT | SURF |
|---|---:|---:|---|
| Matching accuracy | 100% | 100% | Unavailable |
| Mean corner error (px) | 0.747 | 0.245 | Unavailable |
| Mean matching time (ms) | 54.0 | 241.1 | Unavailable |
| Raw OCR CER | 13.40% | 13.40% | Unavailable |
| Registered OCR CER | 12.78% | 12.67% | Unavailable |

These are retained measurements from the previous execution of the same dataset generator and benchmark, not a fresh full benchmark run. The revised tutorial was independently executed in a Jupyter kernel. Accuracy is synthetic known-template accuracy, not real-world generalization. Registration coverage counts correctly matched scans with finite corner error. Runtime excludes OCR and plotting.

## Repository structure

```text
README.md
requirements.txt
benchmark.py
 document_registration_matching_ocr_text_extraction.ipynb
source_cell_map.json
output/     # executed tutorial evidence
outputs/    # full benchmark evidence and CSVs
```

## Detailed tutorial and executed outputs

The following sections follow the corrected notebook in order. Each executable cell has an evidence link or captured output. Function-definition cells do not produce a result until called.


## ORB vs SIFT vs SURF for Document Matching, Registration & OCR Text Extraction:
### Tutorial and Hands-on Proof-of-Concept (PoC)

#### Motivation

The tasks involved in document matching, registration and text extraction include:

* Matching scanned pages to document templates
* Aligning noisy scanned forms, and
* Combining visual cues with OCR and textual signals.

Many of these workflows start with local feature matching. Feature matching allows us to:

* Find correspondences between two document images
* Align scanned forms with templates
* Estimate geometric transformations
* Rectify distorted pages
* Improve OCR quality

Local features remain one of the most important classical computer vision techniques and are widely used in production systems.

#### Learning Objectives

After completing this notebook you should be able to:

* Understand the difference between ORB, SIFT and SURF
* Identify advantages and disadvantages of each method
* Detect and visualize keypoints
* Compute descriptors
* Match features
* Estimate homographies
* Perform document registration
* Answer common questions related to local features

### The document matching & processing problem

Consider the following scenario.

* A pharmaceutical company stores millions of scanned forms.
* Many documents contain:

    - scanner noise
    - skew
    - handwritten notes
    - stamps
    - partial rotations
    - missing pages

* A computer vision system must:

```text
Input Scan
       ↓
Identify Document Type
       ↓
Match to Template
       ↓
Align to Template
       ↓
Perform OCR
       ↓
Extract Information
```

* Feature detectors such as ORB, SIFT and SURF are often the first step of this pipeline.

### Environment Setup
Install `requirements.txt` and Tesseract separately. Do not install both OpenCV wheels. SURF needs a custom nonfree build.

##### Implementation 004 — Imports
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 005 — output**

Executed successfully; no display output (setup, definition or file-writing step).

### Create Project Structure

* To keep experiments organized we create a set of output directories.

    - We will save:

        - generated documents
        - keypoint visualizations
        - feature matches
        - homography results
        - registration results
        - reports

* This organization mirrors how a production project would typically be structured.

##### Implementation 006 — Create Output Folders
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 008 — output**

[Complete captured text](output/cell_evidence/cell_008.txt)

```text
Directories Created

```

### Module 1: Generate synthetic template and scan documents

* Rather than relying on external files, we create a synthetic document that resembles a simple form.
* This allows the notebook to be completely self-contained.
* The document contains:

    - title
    - fields
    - lines
    - document layout structures

* These features create useful keypoints for registration.

#### 1.1 Template documents

##### Implementation 009 — Generate Synthetic Form
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.
The dataset contains five blank forms and 50 filled scans. The first scan is used for the original worked example.

**Executed cell 012 — output**

![Cell 12 output](output/cell_evidence/cell_012_1.png)

**Figure 3.** Executed visualization from cell 012.

[Complete captured text](output/cell_evidence/cell_012.txt)

```text
Generated 5 templates and 50 scans

```

#### 1.2. Degraded scans

##### 1.2.1 Why we use degraded scans

* In a perfect world, every scanned document would look identical to its template.
* Unfortunately, real-world documents contain many distortions:

    - rotation
    - scale changes
    - blur
    - scanner noise
    - photocopy artifacts
    - illumination variation
    - handwritten annotations
    - stamps and markings

* We typically have:

    - noisy scans
    - handwritten pages
    - scanned documents
    - imperfect images
    - document alignment

* A robust document matching system must handle these imperfections before OCR and information extraction can succeed.
* In this section we simulate a degraded scan and use ORB to determine whether the document can still be matched to its template.

##### 1.2.2 Utility function for creating degraded scans

* Instead of manually editing images, we implement a reusable function that:

    - Rotates a document
    - Applies scaling
    - Adds Gaussian noise
    - Applies blur

* This simulates a scanned document.
* Using modular helper functions makes the code easier to maintain, test and reuse in production systems.

##### Implementation 012 — Create Degraded Scan
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 016 — output**

Executed successfully; no display output (setup, definition or file-writing step).

##### 1.2.3. Generate and visualize degraded scans

* We now generate a noisy scanned version of the template.
* Notice that the document still contains its original structure, but the appearance has changed significantly.
* Humans can easily determine it is the same document.
* The challenge is teaching a computer vision system to do the same.

##### Implementation 014 — Generate Degraded Scan
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 019 — output**

![Cell 19 output](output/cell_evidence/cell_019_0.png)

**Figure 4.** Executed visualization from cell 019.

### Module 2: ORB Features Detection

#### 2.1. What Is ORB?

* ORB stands for:
```text
Oriented FAST and Rotated BRIEF
```
* ORB combines:


* **Detector:**

    - FAST: ```Features From Accelerated Segment Test```


* **Descriptor:**

    - BRIEF: ```Binary Robust Independent Elementary Features```


* **Orientation Estimation**:

    - Which provides rotation invariance.

#### 2.2. Why ORB Matters

* ORB is widely used in production because it is:

    - Open source
    - Fast
    - Memory efficient
    - Real-time capable
    - Suitable for large document repositories

* A company like GenAIz may process millions of document pages.
* Computational efficiency therefore matters.

#### 2.3. ORB Processing Pipeline

* ORB performs:

```text
Input Image
↓
FAST Corner Detection
↓
Keypoint Selection
↓
Orientation Assignment
↓
BRIEF Descriptor
↓
Binary Feature Vector
↓
Feature Matching
```

* Unlike SIFT: ```128 floating-point values```

* ORB uses: ```binary descriptors```

* Example:

```text
110010101011001...
```
* This dramatically reduces matching cost.

#### 2.4. ORB Detector Function

* We now implement a reusable ORB detector.
* The function performs both:

    - keypoint detection
    - descriptor extraction

* These are often discussed separately during interviews.

##### Implementation 018 — ORB Detection
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 024 — output**

Executed successfully; no display output (setup, definition or file-writing step).

#### 2.5. Detect ORB Features

* Compute features for:

    - template document
    - degraded document

##### Implementation 020 — ORB Feature Extraction
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 027 — output**

[Complete captured text](output/cell_evidence/cell_027.txt)

```text
Template Keypoints: 1767
Query Keypoints: 3491
Processing Time: 0.0140 sec

```

#### 2.6. Visualize ORB Keypoints

* Keypoints represent locations considered distinctive by the detector.
* Document features include:

    - corners
    - line intersections
    - text corners
    - table boundaries

* These become anchor points used during registration.

##### Implementation 022 — Draw ORB Keypoints
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 030 — output**

![Cell 30 output](output/cell_evidence/cell_030_0.png)

**Figure 5.** Executed visualization from cell 030.

#### 2.7. Quest & Answers

* **Question:**
        - Why compute features on both images?

* **Sample Answer:**
    - Because the subsequent matching stage tries to establish correspondences between keypoints in the first image and keypoints in the second image.
* **Question:**

    - Why ORB rather than SIFT?

* **Sample Answer:**

    - ORB is significantly faster and uses compact binary descriptors.
    - Matching can be performed using Hamming distance, making it attractive for large-scale production systems and real-time applications.

* **Question:**

    - What are ORB weaknesses?

* **Sample Answer:**

    - ORB descriptors are typically less distinctive than SIFT descriptors.
    - This can reduce matching accuracy under severe scale changes, perspective distortions or highly repetitive patterns.

* **Question:**

    0 Why might GenAIz still use ORB?

* **Sample Answer:**

    - A document-processing platform may need to process millions of pages.
    - ORB provides a favorable trade-off between speed, memory usage and matching performance, making it an attractive candidate for large-scale document registration pipelines.

### Module 3: ORB feature matching for document registration

* At this point in the notebook, we have:

```text
Template Document
↓
ORB Features
↓
Keypoints + Descriptors
 
Scanned Document
↓
ORB Features
↓
Keypoints + Descriptors
```

* The next challenge is:

    - How do we determine which keypoints correspond to the same physical location in both documents?

* This process is called Feature Matching.
* For GenAIz-style document processing systems, feature matching is often the bridge between:

```text
Plain Text
Document Detection
↓
Document Registration
↓
OCR
↓
Information Extraction
```

#### 3.1. Why Feature Matching Matters

* Suppose we detected:
```text
    - Template Document:
        - 500 keypoints
 
    - Scanned Document:
        - 520 keypoints
```

* We now need to answer:

```text
Which keypoints represent the same document structures?
```

* Examples:

    - title corners
    - table corners
    - text boundaries
    - line intersections

* Finding these correspondences allows us to estimate the geometric transformation between documents.
* Without matching, registration is impossible.

#### 3.2. ORB Descriptors

* Recall that ORB descriptors are binary vectors.

* **Example:**

```text
Descriptor A: 101011001101001...
Descriptor B: 101011001001001...
```

* Because descriptors are binary, we use:

```text
Hamming Distance instead of: Euclidean Distance used by SIFT.
```

* This is one reason ORB is significantly faster.

#### 3.3. Hamming Distance

* Hamming distance counts the number of bits that differ.

* **Example:**

```text
A = 10110010
B = 10100001
```

* Compare bit-by-bit:

```text
10110010
10100001
   X  XX
```

* Distance:

```text
3
```
* Smaller distance means:

    - More Similar Features

#### 3.4. BFMatcher

* OpenCV provides:
```text
Python
cv2.BFMatcher()
```

* BF stands for:

```text
Brute Force Matcher
```

* The matcher:

    - Takes a descriptor from Image A
    - Compares against all descriptors in Image B
    - Finds nearest neighbors

* Although simple, BFMatcher performs extremely well for documents.

#### 3.5. ORB Feature Matching Function

* We now implement a reusable matching function.

    - The function performs:

```text
Descriptor Matching
↓
Nearest Neighbor Search
↓
Candidate Matches
```

* Later we will improve quality using Lowe's Ratio Test.

##### Implementation 030 — ORB Feature Matching
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 039 — output**

Executed successfully; no display output (setup, definition or file-writing step).

#### 3.6. Compute ORB Matches

* We can now match descriptors between:

```text
Template
↔
Degraded Scan
```

* The matcher returns a list of candidate correspondences.

    - Each match contains:

```text
Query Keypoint
Training Keypoint
Distance
```

##### Implementation 032 — Compute ORB Matches
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 042 — output**

[Complete captured text](output/cell_evidence/cell_042.txt)

```text
Number of ORB Matches: 1029
Best Match Distance: 1.00
Worst Match Distance: 70.00

```

#### 3.7. Understanding Match Distances

* Lower distance means:

```text
Better Match
```

* **Example:**

```text
- Distance = 5
```

    - Excellent match.

* **Example:**

```text
- Distance = 60
```
    - Poor match.

* In practice:

    - Many matches are incorrect.
    - We therefore need a method to reject bad correspondences.

#### 3.8. Visualize Raw Matches

* Before applying any filtering, we visualize the matches.

    - This helps us understand:
```text
match density
match quality
incorrect correspondences
```
    - Visualization is extremely important during development and debugging.

##### Implementation 035 — Visualize Top Matches
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 046 — output**

![Cell 46 output](output/cell_evidence/cell_046_0.png)

**Figure 6.** Executed visualization from cell 046.

#### 3.9. Why Raw Matching Is Not Enough

* The visualization typically contains:

    - correct matches
    - incorrect matches

* A few bad matches can completely destroy:

```text
Homography Estimation
 
Document Registration
 
OCR Alignment
```

* We need a systematic method for rejecting questionable matches.

#### 3.10. Lowe Ratio Test

* Originally proposed by David Lowe.

    - Core idea:

        - A feature should not merely have a good match.

        - It should have a match that is:

```text
Significantly Better than the next-best candidate.
```

**Example:**

* **Good situation:**

```text
Nearest = 15
Second Best = 60
```
    - Very confident.

* **Bad situation:**

```text
Nearest = 15
Second Best = 16
```
    - Ambiguous.
    - Reject.

#### 3.11. KNN Matching

* The ratio test requires:

```text
- Two nearest neighbors
```

* Therefore:

```text
knnMatch(k=2)
```

* Instead of:
```text
match()
```
    - Used previously.

##### Implementation 039 — Ratio Test Matching
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 051 — output**

Executed successfully; no display output (setup, definition or file-writing step).

##### Implementation 040 — Compute Ratio-Test Matches
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 053 — output**

[Complete captured text](output/cell_evidence/cell_053.txt)

```text
Good Matches: 708

```

#### 3.12 Visualize Filtered Matches

* After filtering we generally obtain:

    - fewer matches
    - higher accuracy
    - lower outlier rate

* These matches become the input to:

```text
Homography Estimation
```
which we will implement next.

##### Implementation 042 — Visualize Filtered Matches
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 056 — output**

![Cell 56 output](output/cell_evidence/cell_056_0.png)

**Figure 7.** Executed visualization from cell 056.

#### 3.13. Match Quality Metrics

* Interviewers often ask:

    - How do you know matching is working?
    - We need quantitative measures.

**Examples:**

```text
Number of Keypoints
Number of Matches
Number of Good Matches
Match Retention Rate
```

##### Implementation 044 — Match Statistics
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 059 — output**

[Complete captured text](output/cell_evidence/cell_059.txt)

```text
               Metric        Value
0  Template Keypoints  1767.000000
1     Query Keypoints  3491.000000
2         Raw Matches  1029.000000
3        Good Matches   708.000000
4      Retention Rate     0.688047
```

#### 3.14. Questions & Answers

1. **Question:** Why Hamming distance for ORB?

    - **Model Answer**: ORB produces binary descriptors. Hamming distance efficiently measures the number of differing bits between two binary vectors and is computationally much cheaper than Euclidean distance.

2. **Question:** Why apply Lowe's Ratio Test?

    - **Model Answer:** The ratio test removes ambiguous matches by ensuring the best candidate is significantly better than the second-best candidate. This improves robustness and reduces outliers before homography estimation.

3. **Question:** What metric would you monitor in production?

    - **Model Answer:** I would monitor keypoint count, accepted match count, inlier ratio after RANSAC, registration error, and downstream OCR accuracy. These metrics provide visibility into document quality and registration reliability.

4. **Question:** How is this relevant to GenAIz?

    - **Model Answer:** Document matching pipelines often require aligning scanned forms with reference templates before OCR and information extraction. ORB matching combined with robust filtering can provide the correspondences needed for registration and template alignment in large-scale document-processing systems.

* At this stage we now have:

```text
Template
↓
ORB Keypoints
↓
ORB Descriptors
↓
ORB Matching
↓
Ratio Test Filtering
↓
Reliable Correspondences
```

* The next major step is:

```text
Homography Estimation
↓
Document Registration
↓
Alignment Quality Metrics
```

* Which is one of the highest-probability GenAIz interview topics because it directly addresses template alignment and scanned document registration.`

### Module 4: Homography Estimation, RANSAC, and Document Registration

At this stage we have:

```text
Template Document
↓
ORB Keypoints
↓
ORB Descriptors
↓
Feature Matching
↓
Lowe Ratio Test
↓
Good Correspondences
```

* The next challenge is:

* How do we transform the scanned document so it aligns perfectly with the template?
* This is where Homography Estimation becomes critical.

For the GenAIz role, this is arguably one of the most important concepts in the entire notebook because their job description explicitly discusses:

* matching forms to templates
* document alignment
* registration
* scanned pages
* page ordering
* OCR preprocessing

A homography often serves as the mathematical bridge between:

```text
Feature Matching
↓
Document Registration
↓
OCR
↓
Information Extraction
```

#### 4.1. What Is a Homography?

A homography is a transformation matrix that maps points from one image to another.


* Suppose we have:

```text
Template Document: (x1, y1)
 
and

Scanned Document: (x2, y2)
```

* A homography computes:

```text
Template Point
↓
Transformation Matrix
↓
Scan Point

or vice versa.
```

* The matrix has the form:

```text
| h11 h12 h13 |
| h21 h22 h23 |
| h31 h32 h33 |
```

* This matrix can represent:

- translation
- rotation
- scaling
- perspective distortion
- skew

* All simultaneously.

#### 4.2. Why Homography Matters for Documents

* Consider a scanned page.
    - The scanner may introduce:
        - Rotation
        - Scale Changes
        - Perspective Distortion
        - Skew

    - OCR engines work best when the document resembles the original template.
        - A common pipeline is:

```text
Scan
↓
Feature Matching
↓
Homography
↓
Document Registration
↓
OCR
```
    - Without registration:
        - OCR quality often degrades substantially.

#### 4.3. Why We Need RANSAC

* Even after Lowe's Ratio Test:

    - Some Matches Are Wrong
        - These are called: ```Outliers```

* **Example:**

* Correct Match:
 
```text
Page Corner
↔
Page Corner
```

* Incorrect Match:
```text
Title Letter
↔
Bottom Line
```

* If we blindly use all matches:
    - Homography Fails

* We therefore use:
```text
RANSAC
```

#### 9.4. What Is RANSAC?

* RANSAC stands for:

```text
Random Sample Consensus
```

* Core idea:

```text
Randomly Select Matches
↓
Estimate Model
↓
Test Model
↓
Count Inliers
↓
Repeat Many Times
↓
Select Best Model
```

* Benefits:

    - Robust to outliers
    - Industry standard
    - Widely used for registration
    - OpenCV implementation available

#### 4.5. Homography Estimation Function

* We now implement a production-style reusable function.

    - The function performs:

```text
Matches
↓
Point Extraction
↓
RANSAC
↓
Homography Matrix
↓
Inlier Mask
```

##### Implementation 052 — Estimate Homography Using RANSAC
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 068 — output**

Executed successfully; no display output (setup, definition or file-writing step).

#### 4.6. Compute Homography

* We now estimate the document transformation.

    - Input:

```text
Good Feature Matches
```

    - Output:

```text
Homography Matrix`
Inlier Mask
```

* The inlier mask will identify which matches support the final registration model.

##### Implementation 054 — Compute Homography
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 071 — output**

[Complete captured text](output/cell_evidence/cell_071.txt)

```text
Estimated Homography Matrix:
[[ 1.00258960e+00 -3.93470467e-03  1.45768227e+00]
 [ 3.70936268e-03  1.00124431e+00 -2.37617364e+00]
 [ 2.71868856e-06 -4.48910522e-06  1.00000000e+00]]

```

#### 4.7. Analyze RANSAC Inliers

* The mask returned by OpenCV identifies:

```text
1 = Inlier
0 = Outlier
```
    - This allows us to evaluate:

```text
Homography Reliability
```
    - A strong registration pipeline should typically produce a high inlier ratio.

##### Implementation 056 — Compute Inlier Statistics
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 074 — output**

[Complete captured text](output/cell_evidence/cell_074.txt)

```text
Matches: 708
Inliers: 628
Inlier Ratio: 0.887

```

#### 4.8. Visualize Inlier Matches

* The visualization below shows only matches accepted by RANSAC.
* These are the correspondences that define the final geometric transformation.
* This plot is extremely useful during debugging.

##### Implementation 058 — Visualize RANSAC Inliers
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 077 — output**

![Cell 77 output](output/cell_evidence/cell_077_0.png)

**Figure 8.** Executed visualization from cell 077.

#### 4.9. Document Registration

* We now use the homography matrix to warp the scanned document into template coordinates.

    - This produces:

```text
Template
↔
Registered Document
```
    - At this point both images should be geometrically aligned.

##### Implementation 060 — Register Document
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 080 — output**

[Complete captured text](output/cell_evidence/cell_080.txt)

```text
True
```

#### 4.10. Visualize Registration Results

* We compare:

```text
Template
 
vs
 
Registered Scan
```

* A successful homography should align major structures such as:

    - borders
    - text
    - lines
    - document fields

##### Implementation 062 — Registration Comparison
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 083 — output**

![Cell 83 output](output/cell_evidence/cell_083_0.png)

**Figure 9.** Executed visualization from cell 083.

#### 4.11. Registration Error Metrics

* Interviewers often ask:

    - How do you know registration worked?
        - Visual inspection is useful, but production systems require quantitative metrics.
        - We will compute:
            - MSE: Mean Squared Error
            - MAE: Mean Absolute Error

##### Implementation 064 — Registration Metrics
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.
MSE and MAE against a blank template also measure added text; use ground-truth corner error for geometry.

**Executed cell 086 — output**

Executed successfully; no display output (setup, definition or file-writing step).

##### Implementation 065 — Evaluate Registration
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 088 — output**

[Complete captured text](output/cell_evidence/cell_088.txt)

```text

Registration Metrics
MSE: 315.9597
MAE: 5.8422

```

#### 4.12. Difference Image Visualization

* A useful debugging technique is visualizing registration error.
* Bright pixels indicate disagreement.
* Dark pixels indicate agreement.

##### Implementation 067 — Registration Error Image
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 091 — output**

![Cell 91 output](output/cell_evidence/cell_091_0.png)

**Figure 10.** Executed visualization from cell 091.

#### 4.13. Questions & Answers

1. **Question:** Why use RANSAC instead of all matches?

* **Model Answer:** Real feature matches contain outliers. RANSAC robustly estimates the transformation by identifying the largest set of geometrically consistent correspondences and rejecting incorrect matches.

2. **Question:**  What metric would you trust most?

* **Model Answer:** I typically use a combination of inlier ratio, visual inspection, registration error metrics, and downstream OCR quality. No single metric fully captures registration performance.

3. **Question:** What happens if homography fails?

* **Model Answer:** Possible causes include insufficient overlap, low-texture regions, poor feature quality, repetitive patterns, excessive distortion, or severe noise. In production I would monitor keypoint counts, match counts, and inlier ratios to detect these cases.

4. **Question: ** How is this relevant to GenAIz?

* **Model Answer:** Matching scanned pages to blank templates is fundamentally a registration problem. ORB features, RANSAC filtering, homography estimation, and registration quality evaluation form the core of many document-alignment pipelines that precede OCR and document understanding systems.


* We now have a complete pipeline:

```text
Template
↓
ORB Detection
↓
Descriptor Extraction
↓
Feature Matching
↓
Lowe Ratio Test
↓
RANSAC
↓
Homography
↓
Document Registration
↓
Registration Metrics
```

* This end-to-end workflow is already very close to a realistic document-alignment system that could be used as a preprocessing stage for GenAIz-style OCR and document understanding applications.

### Part # 5: OCR for Document Understanding

* At this point in the notebook we have built a complete classical CV pipeline:

```text
Document
↓
ORB Features
↓
Feature Matching
↓
RANSAC
↓
Homography
↓
Document Registration
```

* The next logical question becomes:

    - Why are we registering documents in the first place?
    - For most document understanding systems:

```text
Registration
↓
OCR
↓
Information Extraction
↓
Document Understanding
```

* OCR is one of the most important concepts in the GenAIz role because the job description explicitly mentions:

```text
OCR
printed text
handwritten text
document processing
information extraction
combining visual and textual signals
```

* This makes OCR one of the highest-probability interview topics.

#### 5.1. Why OCR Matters

* Imagine a pharmaceutical form.
    - Humans immediately understand:

```text
Patient Name: John Smith
```
    - A computer sees:

```text
Pixels
```

    - OCR converts:

```text
Pixels
↓
Characters
↓
Words
↓
Text
```

    - This transformation allows downstream AI systems to:
```text
search documents
extract information
classify forms
validate fields
build knowledge bases
```

#### 5.2. OCR in a GenAIz Pipeline

* A realistic pipeline may look like:

```text
Scanned Document
↓
Document Classification
↓
Feature Matching
↓
Registration
↓
OCR
↓
NER
↓
Information Extraction
↓
Business Rules
```

* Examples:

```text
Patient Name:
Drug Name:
Batch Number:
Expiry Date:
Clinical Trial ID:
```

#### 5.3. OCR Libraries

* Common OCR engines include:
```text
Tesseract
Open Source
EasyOCR
Deep Learning Based
PaddleOCR
```

* State-of-the-Art OCR Platform
```text
AWS Textract
Cloud Service
Azure OCR
Cloud Service
Google Vision OCR
Cloud Service
```

* For interview preparation we will use:

```text
Pytesseract
```

    - because it is:

```text
free
easy to install
commonly used
suitable for demonstrations
```

#### 5.4. Install Tesseract

* Install Python bindings:

```text
pip install pytesseract
```
* Install Engine:

    - Windows:
```text
https://github.com/tesseract-ocr/tesseract
```
    - Ubuntu:
```text
sudo apt install tesseract-ocr
```
    - Verify:
```text
tesseract --version
```

##### Implementation 074 — OCR Imports
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 099 — output**

Executed successfully; no display output (setup, definition or file-writing step).

#### 5.5. OCR Input Quality Matters

* **Interview Question:** Why did we perform registration before OCR?

    - **Strong Answer:**
        - Because OCR accuracy strongly depends on document quality.
        - Registration reduces:
            - rotation
            - skew
            - scale inconsistencies

        - This makes text appear where OCR expects it.
            - The result is: ```Higher OCR Accuracy```.

#### 5.6. OCR Wrapper Function

* Instead of calling Tesseract directly everywhere, we create a reusable helper function.
* This is similar to production systems where OCR engines are encapsulated behind a common interface.

##### Implementation 077 — OCR Helper
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 103 — output**

Executed successfully; no display output (setup, definition or file-writing step).

#### 5.7. OCR on Original Template

* The template contains:

```text
PATIENT INTAKE FORM
```
* We first verify OCR operation on the clean image.

##### Implementation 079 — OCR Template
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 106 — output**

[Complete captured text](output/cell_evidence/cell_106.txt)

```text
PATIENT INTAKE
CONTROLLED RECORD


```

#### 5.8. OCR on Degraded Scan

* Real documents are not perfect.
* The degraded scan contains:
```text
rotation
blur
noise
```
* We now test OCR robustness.

##### Implementation 081 — OCR Degraded Document
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 109 — output**

[Complete captured text](output/cell_evidence/cell_109.txt)

```text
PATIENT INTAKE
Patient ID

R1001

Date

2026-12-08

Clinician

Alex Morgan

Ward

Site 1

Status

PASS

Notes

Reviewed
CONTROLLED RECORD


```

#### 5.9. OCR on Registered Document

* Now we apply OCR after registration.
    - This is often where improvement becomes visible.
    - Pipeline:

```text
Degraded Scan
↓
Registration
↓
OCR
```

##### Implementation 083 — OCR Registered Document
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 112 — output**

[Complete captured text](output/cell_evidence/cell_112.txt)

```text
PATIENT INTAKE
Patient ID

R1001

Date

2026-12-08

Clinician

Alex Morgan

Ward

Site 1

Status

PASS

Notes

Reviewed
CONTROLLED RECORD


```

#### 5.10. Compare OCR Outputs

* We now compare:

    - Template
    - Degraded Scan
    - Registered Scan

* Typical observation:

```text
Template OCR: Best
Registered OCR: Better
Raw Scan OCR: Worst
```

* This demonstrates why registration matters.

##### Implementation 085 — OCR Comparison
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 115 — output**

[Complete captured text](output/cell_evidence/cell_115.txt)

```text
============================================================
TEMPLATE OCR
============================================================
PATIENT INTAKE
CONTROLLED RECORD



============================================================
DEGRADED OCR
============================================================
PATIENT INTAKE
Patient ID

R1001

Date

2026-12-08

Clinician

Alex Morgan

Ward

Site 1

Status

PASS

Notes

Reviewed
CONTROLLED RECORD



============================================================
REGISTERED OCR
============================================================
PATIENT INTAKE
Patient ID

R1001

Date

2026-12-08

Clinician

Alex Morgan

Ward

Site 1

Status

PASS

Notes

Reviewed
CONTROLLED RECORD


```

#### 5.11. OCR Bounding Boxes

* OCR engines do more than text extraction.
    - They can also return:
```text
Word
Location
Confidence
```
* This is extremely useful for downstream processing.

##### Implementation 087 — OCR Bounding Boxes
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 118 — output**

[Complete captured text](output/cell_evidence/cell_118.txt)

```text
Detected Words: 19

```

#### 5.12. Draw OCR Detections

Visualizing OCR detections helps debug:
```text
failures
missed text
poor registration
```
Many production document systems include this type of visual inspection tool.

##### Implementation 089 — Draw OCR Bounding Boxes
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 121 — output**

![Cell 121 output](output/cell_evidence/cell_121_0.png)

**Figure 11.** Executed visualization from cell 121.

#### 5.13. OCR Confidence Scores

* Modern OCR engines return confidence values.

* **Example:**

```text
Word         Confidence
PATIENT         96
INTAKE          97
FORM            98
```

* Low confidence often means:
```text
blur
skew
handwriting
poor scan quality
```
* Production systems frequently use confidence to flag documents for review.

##### Implementation 091 — OCR Confidence Analysis
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 124 — output**

[Complete captured text](output/cell_evidence/cell_124.txt)

```text
Average OCR Confidence: 95.30

```

#### 5.14. Questions & Answers

* **Interview Question:** Is OCR enough to understand a document?

    - **Model Answer:**
        - No.
        - OCR converts images into text, but document understanding requires additional analysis such as classification, entity extraction, template matching, validation, business rules, and contextual reasoning.

* **Interview Question:** Why perform OCR after registration?

    - **Model Answer:**
        - Registration improves geometric consistency, reducing skew and rotation. Cleaner alignment generally improves OCR accuracy and confidence.

* **Interview Question:** How would you evaluate OCR quality?

    - **Model Answer:**
        - I would evaluate:
```text
word accuracy
character accuracy
confidence scores
field extraction accuracy
downstream business-task accuracy
OCR should be evaluated in the context of the final business objective.
```

* **Interview Question:** How does OCR fit into GenAIz?

    - **Model Answer:**

        - The role combines visual and textual information. OCR serves as the bridge between image processing and NLP-driven information extraction, enabling document understanding workflows for scanned forms and handwritten records.


#### 5.15. Key Takeaways

* We now have a realistic document AI pipeline:

```text
Document
↓
ORB Features
↓
Feature Matching
↓
RANSAC
↓
Homography
↓
Registration
↓
OCR
↓
Structured Text
```

* This workflow closely resembles the type of document-understanding architecture discussed in the GenAIz role.

    - Current Pipeline:

```text
Document
↓
Feature Detection
↓
Feature Matching
↓
Registration
↓
OCR
```

* In the next part we can continue with:

```text
OCR Confidence Scoring
Field Extraction
Named Entity Extraction
Template Matching
Document Understanding
```
* Which is where the system begins transitioning from Computer Vision into the OCR + NLP fusion capabilities explicitly mentioned in the GenAIz job description.

### Part # 6: Field Extraction and Structured Document Understanding

* At this point we have built:

```text
Scan
↓
Registration
↓
OCR
↓
Raw Text
```

* However, a business user rarely cares about raw OCR output.
* Suppose OCR produces:

```text
PATIENT INTAKE FORM
Patient Name: John Smith
Date of Birth: 1980-05-23
Patient ID: 123456
Phone: 555-1234
```

* The business application wants:
```text
JSON
{
"patient_name": "John Smith",
"date_of_birth": "1980-05-23",
"patient_id": "123456",
"phone": "555-1234"
}
```

* This conversion is called:

```text
Field Extraction
```
* This is one of the concepts most closely aligned with the GenAIz role because the job description repeatedly discusses:

```text
OCR
Document Understanding
Information Extraction
Visual + Text Fusion
```

* The difference between OCR and Document Understanding is:

```text
OCR: Extract Text
Document Understanding: Extract Meaning
```

#### 6.1. Why Field Extraction Matters

* Imagine processing:

```text
1 Million Documents
```

* Humans do not want:

```text
Raw OCR Text
```
* Humans want:

```text
Patient Name
Lot Number
Batch Number
Drug Name
Clinical Study ID
Expiry Date
```

* Field extraction converts unstructured information into structured information.

#### 6.2. Typical Document AI Pipeline

* A realistic GenAIz-style system may perform:

```text
Document
↓
Registration
↓
OCR
↓
Field Extraction
↓
Validation
↓
Database
↓
Analytics
```

* Without field extraction:

```text
Search Difficult
Validation Difficult
Automation Difficult
```

#### 6.3. Example Form Layout

* Suppose a registered document contains:

```text
PATIENT NAME: John Smith
DATE OF BIRTH: 1985-05-14
PATIENT ID: P12345
PHONE: 604-555-1234
```

* Our goal:
```text
Python
{
"PATIENT_NAME": "John Smith",
"DATE_OF_BIRTH": "1985-05-14",
"PATIENT_ID": "P12345",
"PHONE": "604-555-1234"
}
```

#### 6.4. Structured Extraction Approaches

* Several approaches exist:

1. **Approach 1:**
```text
Template Coordinates:
    - Extract text from fixed regions
```

2. **Approach 2:**
```text
Regular Expressions:
    - Pattern Matching
```

3. **Approach 3:**
```text
NLP Models:
    - NER
    - Transformers
    - LLMs
```
4. **Approach 4:**
```text
Hybrid Systems
    - Most production systems use:
    
Computer Vision
+
OCR
+
Rules
+
NLP
```

#### 6.5. Strategy Used in This Notebook

To keep the demonstration practical and interview-focused we will use:

```text
OCR
+
Keyword Search
+
Regular Expressions
```

* This resembles many industrial solutions used before introducing deep learning.

##### Implementation 099 — Imports
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 133 — output**

Executed successfully; no display output (setup, definition or file-writing step).

#### 6.6. Helper Function: Text Cleanup

* OCR often introduces:

```text
Extra Spaces
Blank Lines
Unexpected Character
```
Before extraction we normalize the text.

##### Implementation 101 — OCR Cleanup Utility
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 136 — output**

Executed successfully; no display output (setup, definition or file-writing step).

#### 6.7. Example OCR Document

* For demonstration purposes we create a simulated OCR output.
    - In production this text would come from the OCR stage.

##### Implementation 103 — Sample OCR Output
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 139 — output**

[Complete captured text](output/cell_evidence/cell_139.txt)

```text
PATIENT NAME: John Smith
DATE OF BIRTH: 1985-05-14
PATIENT ID: P12345
PHONE: 604-555-1234
Illustrative text only; not measured OCR.

```

#### 6.8. Field Extraction Function

* The following function demonstrates a realistic extraction strategy.

* The system:

```text
Searches For Labels
↓
Extracts Values
↓
Creates Structured Output
```

##### Implementation 105 — Extract Key Fields
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 142 — output**

Executed successfully; no display output (setup, definition or file-writing step).

#### 6.9. Execute Field Extraction

* We now convert raw OCR text into structured data.
* This is often the first major value-generating step for the customer.

##### Implementation 107 — Extract Fields
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 145 — output**

[Complete captured text](output/cell_evidence/cell_145.txt)

```text
{'PATIENT_NAME': 'John Smith',
 'DATE_OF_BIRTH': '1985-05-14',
 'PATIENT_ID': 'P12345',
 'PHONE': '604-555-1234'}
```

#### 6.10. Save Structured Output

*  Most enterprise systems eventually store the extracted data in:

```text
Database
JSON
CSV
API
```

* JSON is one of the most common choices.

##### Implementation 109 — Save JSON
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 148 — output**

[Complete captured text](output/cell_evidence/cell_148.txt)

```text
JSON Saved

```

#### 6.11. Field Validation

* Production systems rarely trust OCR blindly.
* Validation is critical.
* Example:

```text
Date Format
Patient ID Format
Phone Format
```

* This is especially important in:

```text
Healthcare
Life Sciences
Pharmaceutical Applications
```

* Which are GenAIz target domains.

##### Implementation 111 — Validation Utilities
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 151 — output**

Executed successfully; no display output (setup, definition or file-writing step).

##### Implementation 112 — Validate Extracted Fields
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 153 — output**

[Complete captured text](output/cell_evidence/cell_153.txt)

```text
Date Valid: True

```

#### 6.12. Template-Based Extraction

Many document systems know exactly where fields should appear.

* **Example:**

```text
Patient Name
```
    
    - Always appears between X1,Y1 and X2,Y2

* This allows:

```text
Document Registration
↓
Region Cropping
↓
OCR
↓
Field Extraction
```

* Interestingly, this is exactly why our earlier registration stages matter.

    - Once the document is aligned to the template:

```text
Field Locations Become Stable
making extraction much easier.
```

#### 6.13. GenAIz-Relevant System Design Discussion

A realistic GenAIz-style workflow might perform:

```text
Determine Document Type
↓
Match To Template
↓
Register Document
↓
OCR
↓
Extract Fields
↓
Validate Results
↓
Route Workflow
```

* **Examples:**

```text
Conformity Reports
Laboratory Records
Clinical Documents
Submission Forms
Quality Records
```

* These document-centric workflows are closely aligned with the types of regulated-industry solutions described by GenAIz.

#### 6.14. Questions & Answers

1. **Question: ** What is the difference between OCR and field extraction?

* **Model Answer:** OCR converts pixels into text. Field extraction converts OCR text into structured business information such as names, dates, IDs, or product codes.

2. **Question: ** Why perform document registration before field extraction?

* **Model Answer: **Registration aligns the document to a template. Once aligned, expected field locations become predictable, improving OCR and extraction accuracy.

3. **Question:** Why not use OCR alone?

* **Model Answer:** OCR provides raw text but no understanding of which information is important. Field extraction identifies and structures the specific information required by downstream business processes.

4. **Question:** How would you handle OCR mistakes?

* **Model Answer: ** I would combine confidence scores, validation rules, template constraints, business logic, and human review workflows for low-confidence cases.

5. **Question: ** What would a deep-learning alternative look like?

* **Model Answer: ** Modern systems may use LayoutLM, Donut, Vision Transformers, multimodal models, or LLM-based extraction to directly convert document images into structured outputs.

#### 6.15. Key Takeaways

* We have now built the following pipeline:

```text
Document
↓
ORB
↓
Feature Matching
↓
RANSAC
↓
Homography
↓
Registration
↓
OCR
↓
Field Extraction
↓
Structured JSON
```

* This is now much closer to a real document-understanding system than a simple computer-vision demonstration.
* At this point the notebook already covers a substantial portion of the GenAIz workflow:
```text
Plain Text
Document Matching
Document Registration
OCR
Field Extraction
```

* The most logical next section is:

    - Part 7: Template Matching, Page Classification, and Handling Missing Pages because these topics map almost directly to one of the strongest requirements in the GenAIz job description:

```text
- Match scanned pages to the correct template even when pages are missing, extra, or out of order.
```

### Part 7: Template Matching, Page Classification, and Handling Missing Pages

* This section is arguably the closest match to the GenAIz job description.
* Notice how closely the following requirements map to the posting:

    - Match scanned pages to blank forms

* Pages may be
```text
- missing
- extra
- duplicated
- out of order
```
* A traditional OCR system does not solve this problem.
    - Instead, we need a higher-level document understanding workflow.

#### 7.1. Why Template Matching Matters

Consider the following situation:

* A document package arrives containing:

```text
Page 1
Page 3
Page 5
Unknown Page
Page 2
```

* Problems:

```text
Pages out of order
Missing pages
Unexpected pages
```

* The system must determine:

```text
Which template belongs to which page?
Before extraction can begin.
```

#### 7.2. GenAIz Example Scenario

Imagine a pharmaceutical submission package.

* The system maintains:

```text
Template A
Template B
Template C
Template D
```

* Incoming scan:

```text
Unknown Page
```

* The AI system must answer:

```text
Which template
most closely matches
this page?
```

* This is a template matching problem.

#### 7.3. Traditional Workflow

Classical Computer Vision approach:

```text
Page
↓
ORB Features
↓
Feature Matching
↓
Similarity Score
↓
Best Template
```

* Modern alternatives:

```text
CNN
Vision Transformer
CLIP
Document Foundation Models
```
* However, a classical solution is still highly relevant and interview-worthy.

#### 7.4. Building a Template Library

In production systems we often maintain:
```text
Python
template_library = {
"PatientForm": Image,
"LabReport": Image,
"InsuranceForm": Image,
"ClinicalTrialForm": Image
}
```
Incoming pages are compared against the library.

##### Implementation 122 — Create Simple Template Library
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 164 — output**

[Complete captured text](output/cell_evidence/cell_164.txt)

```text
['PATIENT INTAKE', 'QUALITY CONTROL', 'SAFETY REVIEW', 'BATCH RELEASE', 'EQUIPMENT LOG']

```

#### 7.5. Template Similarity Metric

How do we compare pages?

* **Option 1:**

```text
OCR Text Similarity
```

* **Option 2:**

```text
Image Correlation
```

* **Option 3:**

```text
Feature Matching Score
```

* For document registration systems, feature matching is often preferred because it remains robust to:
```text
rotation
scale
```

#### 7.6. Feature-Match Similarity Score

* A simple similarity measure:

```text
Number Of Good Matches
```

* More good matches generally indicate a stronger relationship between:

```text
Template
and 
Query Page
```

##### Implementation 125 — Compute Template Similarity
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 168 — output**

Executed successfully; no display output (setup, definition or file-writing step).

#### 7.7. Evaluate Template Similarity

* We now compare our registered page against the template library.
* The template with the highest score becomes the predicted document type.

##### Implementation 127 — Template Selection
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 171 — output**

[Complete captured text](output/cell_evidence/cell_171.txt)

```text
          Template  Score
0   PATIENT INTAKE    708
4    EQUIPMENT LOG    496
3    BATCH RELEASE    468
1  QUALITY CONTROL    455
2    SAFETY REVIEW    435
```

#### 7.8. Best-Matching Template

Most systems select:

```text
Highest Similarity Score
```
as the predicted page type.

* This simple strategy is surprisingly effective for many structured forms.

##### Implementation 129 — Select Best Match
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 174 — output**

[Complete captured text](output/cell_evidence/cell_174.txt)

```text
Selected Template: PATIENT INTAKE
Similarity Score: 708

```

#### 7.9. Multi-Page Document Matching

Now consider a more challenging problem.

* We receive:
```text
Template Set
 
T1
T2
T3
T4
```
* and

```text
Scanned Pages
 
P3
P1
P4
```

* Pages are:
```text
Out Of Order
Missing
```

* We must determine:

```text
P1 -> T1
P3 -> T3
P4 -> T4
Missing T2
```

* This becomes an assignment problem.

#### 7.10. Assignment Matrix

One common strategy:

* Build a similarity matrix.

* **Example:**

```text
          T1   T2   T3   T4

P1         95   15   20   18

P3         10   25   90   19

P4         15   18   21   88
```
* Goal:

    - Find Best Global Assignment
    - Rather than matching each page independently.

#### 7.11. Why Global Assignment Matters

Suppose:

```text
Page 1 matches Template 1 an Template 2
```

* A greedy approach may make mistakes.
* Global optimization avoids:
```text
duplicate assignments
template conflicts
page-order inconsistencies
```

* This is one reason GenAIz specifically mentions:

```text
Global optimization
rather than Page-by-page matching
```

#### 7.12. Introduction to Hungarian Assignment
The Hungarian algorithm maximizes total similarity under a one-to-one assignment constraint. Inputs: a similarity matrix. Outputs: assigned row and column indices. Missing columns are unoccupied slots. Rejection requires dummy columns or a threshold; the following small example only demonstrates assignment.

##### Implementation 134 — Example Similarity Matrix
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 180 — output**

[Complete captured text](output/cell_evidence/cell_180.txt)

```text
Illustrative assignment: [(0, 0), (1, 2), (2, 3)]

```

#### 7.13. Missing Pages

* In the real world:

```text
Pages Missing
```
is extremely common.

* **Examples:**
```text
scanner skipped page
page lost
page damaged
page never submitted
```

* The system must identify:

```text
Expected Pages
vs
Observed Pages
```

##### Implementation 136 — Missing Page Detection
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 183 — output**

[Complete captured text](output/cell_evidence/cell_183.txt)

```text
Missing Pages:
{'PAGE_2'}

```

#### 7.14. Extra Pages

The opposite problem also occurs.

* Unexpected pages may appear:

```text
Duplicate Pages
Wrong Form
Additional Attachment
```

* These are often called:

```text
Unassigned Pages
```

##### Implementation 138 — Extra Page Detection
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 186 — output**

[Complete captured text](output/cell_evidence/cell_186.txt)

```text
Illustrative extra pages: {'FAX_COVER'}

```

#### 7.15. Quality Metrics

* For document-package reconstruction we typically track:

```text
Template Classification Accuracy
Assignment Accuracy
Missing Page Detection Accuracy
False Positive Rate
```

* Unlike OCR systems:

```text
Word Accuracy
```
is not sufficient.

#### 7.16. Questions & Answers

1. **Question:** Why not classify each page independently?

* **Model Answer:** Independent classification can lead to duplicate assignments and inconsistencies. Global optimization incorporates information from the entire document package and generally produces more reliable results.

2. **Question:** How would you detect missing pages?

* **Model Answer:** Compare expected templates against assigned templates. Any template without a corresponding page is flagged as missing.

3. **Question:** Why use ORB instead of OCR text for template matching?

* **Model Answer:** ORB can leverage visual structure and layout information. OCR may fail when text quality is poor or when pages contain large graphical components.

4. **Question:** What happens if two templates look very similar?

* **Model Answer:** I would combine multiple signals including visual features, OCR text, page sequence constraints, template metadata, and assignment optimization.

* **Question:** How does this relate to GenAIz?

* **Model Answer:**  One of the core responsibilities described in the role is matching scanned pages to blank forms even when pages are out of order or missing. Template matching, missing-page detection, and global assignment are exactly the types of techniques used to solve that problem.

#### 7.17. Key Takeaways

* We have now expanded the pipeline to:

```text
Scanned Pages
↓
ORB Matching
↓
Template Matching
↓
Page Classification
↓
Assignment
↓
Missing Page Detection
↓
OCR
↓
Field Extraction
```

* This workflow is now extremely close to the type of end-to-end document understanding pipeline that GenAIz appears to be building.

* At this point we have covered:

```text
ORB
Matching
RANSAC
Homography
Registration
OCR
Field Extraction
Template Matching
Missing Pages
```

* The most logical next section is:

**Part # 8: SIFT Deep Dive and ORB vs SIFT Comparison:**

    - Because an interviewer will almost certainly ask:

```text
Why ORB?
Why not SIFT?
When would SIFT be better?
```

* That is one of the most likely technical discussions for this role.

### Part # 8: SIFT Deep Dive and ORB vs SIFT Comparison

At this point in the notebook, we have developed an entire document-understanding pipeline using ORB.

A GenAIz interviewer will very likely ask:

* Why did you choose ORB?
* Followed immediately by:
* Why not SIFT?

or

* When is SIFT a better choice?

This section prepares you to answer those questions confidently.

#### 8.1. Why Learn SIFT if ORB Already Works?

* A common interview mistake is saying:

```text
ORB is faster.
```

Therefore ORB is better. This is incomplete.

* A stronger answer is:

```text
Every algorithm involves tradeoffs.
```

* I choose the approach that best fits the business requirements. A senior engineer should always think in terms of:

```text
Accuracy
Robustness
Speed
Cost
Maintainability
rather than selecting algorithms based on popularity.
```


#### 8.2. What is SIFT?

SIFT stands for:

```text
Scale Invariant Feature Transform
```

* Developed by:

```text
David Lowe
```

* SIFT became one of the most influential feature matching algorithms in computer vision.
* Many modern approaches still build upon ideas introduced by SIFT.

#### 8.3. Why SIFT Was Revolutionary

* Before SIFT:

```text
Image Rotation
Scale Changes
Noise
```
often caused matching systems to fail.

* SIFT introduced:

```text
Scale Invariance
Rotation Invariance
Robust Descriptors
```

allowing images to match successfully even under substantial transformations.

#### 8.4. SIFT Pipeline Overview

* SIFT performs:

```text
Image
↓
Scale Space Creation
↓
Difference Of Gaussians
↓
Keypoint Detection
↓
Orientation Assignment
↓
Descriptor Creation
```

* Output:

```text
Keypoints
Descriptors
similar to ORB.
```

#### 8.5. ORB vs SIFT Philosophy

* ORB focuses on:

```text
Speed
```

* SIFT focuses on:

```text
Distinctiveness
```

* Simplified comparison:
```text
ORB: Fast and Lightweight
SIFT: Powerful and Precise
```

#### 8.6. ORB Descriptor

* ORB descriptor:

```text
Binary
```
    - Example:

```text
1010110011010...
```
    - Descriptor size: 32 bytes

    - Matcher:

```text
Hamming Distance
```
    - Fast.
    - Very compact.

#### 8.6. SIFT Descriptor

SIFT descriptor:

```text
Floating Point Vector
```

    - Descriptor size:

```text
128 Dimensions
```
    - Example:

```text
0.34
0.81 
0.14
 
...
```

    - Matcher:
```text
Euclidean Distance
```
    - More expensive computationally.
    More informative.

#### 8.7. Why SIFT Often Produces Better Matches

SIFT uses:

```text
Gradient Histograms
```
around each keypoint.

* The descriptor captures:

```text
Local Structure
Texture
Edge Geometry
Orientation
```
This often yields:

```text
More Distinctive Features
```
than ORB.

#### 8.8. Relevance

Suppose we have:

```text
Poor Scan
Heavy Noise
Perspective Distortion
Photocopy Artifacts
Under these conditions:
```


* SIFT

    - May outperform ORB.
    - This can directly affect:

```text
Registration Accuracy
Template Matching
OCR Success
```

#### 8.9. SIFT Implementation

* OpenCV provides a simple SIFT implementation.
* We create a reusable helper function that mirrors the ORB design used earlier.

##### Implementation 143 — SIFT Feature Detection
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 192 — output**

Executed successfully; no display output (setup, definition or file-writing step).

#### 8.10. Extract SIFT Features

We compute SIFT features for both:

```text
Template
Degraded Scan
```
and compare results with ORB.

##### Implementation 145 — SIFT Feature Extraction
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 195 — output**

[Complete captured text](output/cell_evidence/cell_195.txt)

```text
Template Keypoints: 404
Query Keypoints: 769

```

#### 8.11. Visualize SIFT Keypoints

SIFT often identifies:

```text
Fewer
```
but

```text
More Stable
keypoints than ORB.
Visualization helps understand the difference.
```

##### Implementation 147 — Draw SIFT Keypoints
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 198 — output**

![Cell 198 output](output/cell_evidence/cell_198_0.png)

**Figure 12.** Executed visualization from cell 198.

#### 8.12. Matching SIFT Features

Unlike ORB:

```text
Binary Descriptors
```

* SIFT uses:

```text
Float Descriptors
```
* Therefore:

```text
Euclidean Distance
```
is used rather than Hamming distance.

##### Implementation 149 — SIFT Ratio Test Matching
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 201 — output**

Executed successfully; no display output (setup, definition or file-writing step).

##### Implementation 150 — SIFT Matching
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 203 — output**

[Complete captured text](output/cell_evidence/cell_203.txt)

```text
Good SIFT Matches: 230

```

#### 8.13. SIFT Homography Estimation

We can use the exact same RANSAC pipeline developed for ORB:
* The matching algorithm changes, but the registration pipeline remains largely identical.

##### Implementation 152 — SIFT Homography
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 206 — output**

[Complete captured text](output/cell_evidence/cell_206.txt)

```text
[[ 1.00252344e+00 -3.82306868e-03  1.46123594e+00]
 [ 3.97820837e-03  1.00162218e+00 -2.38493880e+00]
 [ 2.30718209e-06 -3.84599933e-06  1.00000000e+00]]

```

##### Implementation 153 — Count SIFT Inliers
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 208 — output**

[Complete captured text](output/cell_evidence/cell_208.txt)

```text
Inlier Ratio: 0.8956521739130435

```

#### 8.14. ORB vs SIFT Benchmark

Now we quantitatively compare both approaches. This is exactly the type of analysis a senior CV engineer should perform.

##### Implementation 155 — ORB vs SIFT Comparison
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 211 — output**

[Complete captured text](output/cell_evidence/cell_211.txt)

```text
  Algorithm  Keypoints  GoodMatches  InlierRatio
0       ORB       1767          708     0.887006
1      SIFT        404          230     0.895652
```

#### 8.15. Expected Results

Typical observations:

* SIFT:
    - Higher Inlier Ratio
    - Higher Accuracy
    - Slower Runtime

* ORB
    - Lower Runtime
    - Lower Memory
    - Better Scalability



#### 8.16. When We Should Choose ORB?

I would typically choose ORB when:

* Large Document Volume
* Real-Time Requirements
* Resource Constraints

* **Examples:**

* mobile systems
* edge devices
* large-scale document repositories


#### 8.17. When We Should Choose SIFT?:

I would typically choose SIFT when:

* Maximum Registration Accuracy
* Poor Image Quality 
* Significant Distortion
* High Value Documents

* **Examples:**

* scientific imaging
* medical imaging
* low-volume critical workflows


#### 8.18. Questions & Answers

* **Question:** Why not always use SIFT?

* **Model Answer:**  Although SIFT often provides more robust matching, it is computationally more expensive. The choice depends on workload, latency requirements, and infrastructure constraints.

* **Question:** If SIFT is better, why is ORB still popular?

* **Model Answer:** ORB offers an attractive balance between accuracy, speed, memory usage, and scalability, making it suitable for many production applications.

* **Question:** Would you deploy ORB or SIFT at GenAIz?

* **Model Answer:** I would benchmark both approaches using representative document datasets and compare registration accuracy, OCR quality, runtime, and infrastructure costs. The selection should be data-driven rather than preference-driven.

* **Question:** What's the biggest practical difference?

* **Model Answer:** SIFT descriptors are more distinctive and often produce stronger geometric consistency. ORB descriptors are much smaller and faster to compute and compare.


#### 8.19.  Key Takeaways

We now understand:

* ORB
    - Fast
    - Lightweight
    - Production-Friendly

* SIFT
    - More Robust
    - More Accurate
    - More Expensive

A strong answer is not:

* ORB is best
or
* SIFT is best

A strong answer is:

* I would evaluate both using representative GenAIz documents and choose the solution that best satisfies business, accuracy, and scalability requirements.

At this point we have covered:

* ORB
* Feature Matching
* RANSAC
* Homography
* Registration
* OCR
* Field Extraction
* Template Matching
* Missing Pages
* SIFT
* ORB vs SIFT

The next logical section is:

* Part 9: SURF Deep Dive and ORB vs SIFT vs SURF Final Comparison

### Part 9:  SURF Deep Dive and ORB vs SIFT vs SURF Final Comparison

At this point we have studied:

* ORB
    - Fast
    - Efficient
    - Production Friendly

* SIFT
    - Robust
    - Accurate
    - High Quality

A natural question is:

* If ORB is fast and SIFT is accurate, where does SURF fit?
* This section completes the classical feature-matching family and gives you the ability to discuss all three methods confidently during a GenAIz interview.

#### 9.1. What is SURF?

SURF stands for:

```text
Speeded-Up Robust Features
```

SURF was developed as:

* A Faster Alternative To SIFT with the goal of preserving much of SIFT's robustness while reducing computational cost.

Historically:

```text
SIFT
    ↓
SURF
    ↓
ORB
```

represents the evolution toward increasingly efficient feature-matching systems.

#### 9.2. Motivation Behind SURF

* SIFT worked extremely well, but was computationally expensive.
* Researchers wanted:
    - Faster Detection
    - Faster Description
    - Good Robustness without sacrificing too much accuracy.
    - SURF was designed to fill this gap.


#### 9.3. SURF Pipeline Overview

SURF performs:

```text
Image
    ↓
Integral Images
    ↓
Hessian-Based Detector
    ↓
Orientation Assignment
    ↓
Descriptor Generation
```

Output:

* Keypoints
* Descriptors

very similar to SIFT.

#### 9.4. Integral Images

One of SURF's key innovations is:

* Integral Images
* The idea:
    - Instead of repeatedly summing pixel neighborhoods,
    - SURF precomputes cumulative sums.
* This allows:
    - Extremely Fast Region Evaluation which accelerates feature detection.

#### 9.5. Hessian Matrix Detector

* ORB uses:

    -  Corners

* SIFT uses:

    - Difference of Gaussians

* SURF uses:

    - Hessian Matrix
    - The Hessian identifies blob-like structures and distinctive image regions.
    - These regions often provide stable matching points.

#### 9.6. Descriptor Size

Typical descriptor sizes:

* ORB: 32 Bytes
* SURF: 64 Dimensions
* SIFT: 128 Dimensions

* This is one reason SURF often sits between ORB and SIFT in terms of:

    - Accuracy
    - Memory
    - Speed
      
#### 9,7. Important Practical Note

SURF: 

* Requires: opencv-contrib-python
* May not be available in every OpenCV installation.
* This is important in production environments.
* Always verify that:
    - cv2.xfeatures2d is available.

#### 9.8. SURF Helper Function

We implement SURF exactly as we implemented ORB and SIFT. Maintaining a consistent API makes experimentation easier.

##### Implementation 159 — SURF Feature Detection
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 216 — output**

[Complete captured text](output/cell_evidence/cell_216.txt)

```text
SURF unavailable: module 'cv2' has no attribute 'xfeatures2d'

```

#### 9.9 Detect SURF Features

We compute SURF keypoints for:

- Template
- Registered Scan

and compare them with ORB and SIFT.

##### Implementation 161 — SURF Feature Extraction
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 219 — output**

[Complete captured text](output/cell_evidence/cell_219.txt)

```text
Skipped: genuine SURF unavailable

```

#### 9.10. Visualize SURF Features

Visualization helps reveal:

* Feature Density
* Feature Distribution
* Feature Stability across the document.

##### Implementation 163 — Draw SURF Features
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 222 — output**

[Complete captured text](output/cell_evidence/cell_222.txt)

```text
Skipped: genuine SURF unavailable

```

#### 9.11. SURF Matching

SURF descriptors are floating-point vectors.

Therefore:

* Euclidean Distance is used.
* The matching process is almost identical to SIFT.

##### Implementation 165 — SURF Matching
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 225 — output**

[Complete captured text](output/cell_evidence/cell_225.txt)

```text
Skipped: genuine SURF unavailable

```

#### 9.12. SURF Homography

We now estimate the document transformation.
Notice how all classical methods eventually feed into the same registration pipeline.

##### Implementation 167 — SURF Homography
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 228 — output**

[Complete captured text](output/cell_evidence/cell_228.txt)

```text
Skipped: genuine SURF unavailable

```

##### Implementation 168 — SURF Inlier Statistics
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 230 — output**

[Complete captured text](output/cell_evidence/cell_230.txt)

```text
Skipped: genuine SURF unavailable

```

#### 9.13. Three-Way Comparison

We now compare:

* ORB
* SIFT
* SURF

from the perspective of document registration.

##### Implementation 170 — ORB vs SIFT vs SURF
Execute this step after the preceding cells. Outputs are captured in the notebook and in the corresponding evidence directory.

**Executed cell 233 — output**

[Complete captured text](output/cell_evidence/cell_233.txt)

```text
  Algorithm  Keypoints  GoodMatches  InlierRatio
0       ORB       1767          708     0.887006
1      SIFT        404          230     0.895652
SURF: not measured

```

#### 9.14. Typical Behavior

Observed in many document-registration problems:

Property	ORB	SURF	SIFT
Speed	Excellent	Good	Moderate
Memory	Excellent	Good	Moderate
Matching Accuracy	Good	Good-Very Good	Excellent
Scale Robustness	Moderate	Good	Excellent
Production Simplicity	Excellent	Moderate	Good

#### 9.15. Questions & Answers

* **Question:** What Would I Use At GenAIz?
* **ANswer:** I would start by benchmarking ORB, SURF, and SIFT on representative document datasets. The final decision should be based on registration accuracy, OCR quality, runtime performance, infrastructure cost, and maintainability rather than personal preference.

This answer demonstrates:

* Engineering Thinking
* Data-Driven Decisions
* Production Mindset

#### 9.16. Recommended Practical Strategy

For a hiven document matching system:

* Phase 1

    - Prototype:
        - SIFT
    - Reason:
        - Maximum Robustness

* Phase 2

    - Benchmark:
        - ORB
    - Reason:
        - Lower Cost
        - Higher Speed

* Phase 3

    - Production Selection
        - Choose based upon:
            - Registration Accuracy
            - OCR Accuracy 
            - Scalability


#### 9.17. Classical CV vs Deep Learning

A surprisingly common topic:

* **Question:** Why use classical CV at all?

* **Strong answer:**

  
    - Document Registration
    - Template Matching
    - Homography Estimation
    - Geometric Alignment

are often solved very effectively using classical methods.

* Deep learning may be added later for:

    - Classification
    - Layout Understanding
    - Entity Extraction
    - Multimodal Reasoning

#### 9.18. Final Questions & Answers

1. **Question:** Why would ORB outperform SIFT?

* **Model Answer:** When computational cost, memory usage, and throughput are critical, ORB may provide sufficient accuracy at a much lower cost.

2. **Question:** 

Why would SIFT outperform ORB?

* **Model Answer:** SIFT descriptors are more distinctive and generally handle scale and geometric distortions more robustly.

3. **Question:** Where does SURF fit?

* **Model Answer:** SURF historically provided a compromise between SIFT accuracy and ORB efficiency, though modern systems often compare ORB directly against SIFT.

4. **Question:**  What would you deploy first?

* **Model Answer:**  I would start with the most accurate approach, establish a performance baseline, then evaluate computationally cheaper alternatives while measuring business impact.

5. **Question:**  How would you evaluate success?

* **Model Answer:**  I would track registration accuracy, inlier ratio, OCR accuracy, field extraction accuracy, processing speed, and end-to-end document understanding performance.


#### 9.18. Summary

We have now built a complete interview-focused workflow:

```text
ORB
    ↓
Feature Matching
    ↓
Lowe Ratio Test
    ↓
RANSAC
    ↓
Homography
    ↓
Registration
    ↓
OCR
    ↓
Field Extraction
    ↓
Template Matching
    ↓
Missing Page Detection
```
and compared:

* ORB
* SIFT
* SURF

from both:

* Computer Vision Perspective
 
and
 
*  Product Perspective

At this point you will be prepared for a significant portion of the classical computer vision questions, particularly around:

* Document Matching
* Document Registration
* Template Alignment
* OCR Preprocessing
* Missing Pages
* Feature Matching
* Classical CV Tradeoffs

### Module 10 — Full 50-scan benchmark
The preceding modules are worked examples. This module evaluates all five candidates for every scan, using scan-to-template homographies and measured OCR. Set `RERUN=True` to regenerate all measurements. The supplied CSVs are actual results from the earlier execution of the same benchmark module, not from the single-page tutorial.

**Executed cell 237 — output**

[Complete captured text](output/cell_evidence/cell_237.txt)

```text
        correct  coverage  ...  matching_seconds  inlier_ratio
method                     ...                                
ORB         1.0       1.0  ...          0.054000      0.879593
SIFT        1.0       1.0  ...          0.241127      0.732675

[2 rows x 7 columns]
{
  "ORB": "available",
  "SIFT": "available",
  "SURF": "module 'cv2' has no attribute 'xfeatures2d'"
}

```

#### 10.1 — Evidence gallery
Inspect measured classification, geometric corner error and OCR error. Lower corner error and CER are better. Pixel difference against blank forms includes filled fields and is not pure alignment error.

**Executed cell 239 — output**

![Cell 239 output](output/cell_evidence/cell_239_0.png)

**Figure 13.** Executed visualization from cell 239.

![Cell 239 output](output/cell_evidence/cell_239_1.png)

**Figure 14.** Executed visualization from cell 239.

![Cell 239 output](output/cell_evidence/cell_239_2.png)

**Figure 15.** Executed visualization from cell 239.

![Cell 239 output](output/cell_evidence/cell_239_3.png)

**Figure 16.** Executed visualization from cell 239.

![Cell 239 output](output/cell_evidence/cell_239_4.png)

**Figure 17.** Executed visualization from cell 239.

![Cell 239 output](output/cell_evidence/cell_239_5.png)

**Figure 18.** Executed visualization from cell 239.

![Cell 239 output](output/cell_evidence/cell_239_6.png)

**Figure 19.** Executed visualization from cell 239.

![Cell 239 output](output/cell_evidence/cell_239_7.png)

**Figure 20.** Executed visualization from cell 239.

## Lessons learned and future work

SIFT produced lower corner error, while ORB was faster in the retained benchmark. OCR improvements were modest. Inlier ratios are not calibrated confidence. Blank-template differences include filled text. The field extraction example uses illustrative text; the full benchmark uses actual OCR. Hungarian assignment is demonstrated on an illustrative matrix, not evaluated on real multi-page packets. Future work: OCR-based score fusion, actual handwriting, mixed and missing pages, calibrated rejection, real scans, paired statistical analysis and deep learning baselines.

## References

- [OpenCV feature matching](https://docs.opencv.org/4.x/dc/dc3/tutorial_py_matcher.html)
- [SIFT paper](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)
- [Tesseract documentation](https://tesseract-ocr.github.io/)
- [SciPy linear assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)

## Verification

All executable cells ran in a fresh Jupyter kernel with SURF explicitly skipped. The source-cell map traces the original uploaded notebook to this revision. The original homography helper already correctly maps scan coordinates to template coordinates; it was retained. No SURF measurements are claimed.

