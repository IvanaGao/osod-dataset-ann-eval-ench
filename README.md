<div align="center">
  <h2>Object Instance Detection Challenge @ CVPR2025</h2>
  <img src="apweb2025/wps.png">
</div>

<div align="center">
  <div align="left" style="display: inline-block; text-align: left;"></div>
</div>

## Introduction
[APWEB-AWIM](https://apweb2025.sau.edu.cn/)
The Asia Pacific Web (APWeb) and Web-Age Information Management (WAIM) Joint International Conference on Web and 
Big Data (APWeb-WAIM) is aiming at attracting professionals of different communities related to Web and 
Big Data who have common interests in interdisciplinary research to share and exchange ideas, experience and 
the underlying techniques and applications, including Web technologies, database systems, information management, 
software engineering and big data. 

## Paper Title
MLLM-Based Evaluation and Enhancement of Open-Set Object Detection Dataset Annotations

## Abstract
In open-set object detection, low-quality datasets undermine model performance and training efficiency, 
leading to inaccurate category prediction and misaligned bounding box(bbox). 
Although these issues are well recognized, current research lacks effective methods for dataset quality assessment, 
while manual inspection remains costly and impractical for large-scale datasets. 
To address this, we propose a set of evaluation metrics specifically designed for open-set object detection, 
including category mislabeling rate, bbox offset rate, bbox redundancy rate, 
and—most notably—the image content utilization rate, to enhance assessment comprehensiveness. 
Building on these metrics, we develop an automated annotation enhancement method that leverages 
Multimodal Large Language Models (MLLMs) to correct and enrich dataset annotations. Experiments on Objects365, GQA, 
and RefCOCO demonstrate that our approach substantially improves both dataset quality and downstream detection
performance. Specifically, our enhanced GQA dataset increases the zero-shot performance of OV-DINO on COCO2017_val by 
8.6 mAP, while the refined RefCOCO annotations double training efficiency and yield a 22.8 mAP improvement.

## Contribution
We highlight the importance of dataset annotation quality for improving open-set object detection performance, 
shifting attention from solely increasing model size or data volume.

We propose a set of quality evaluation metrics specifically designed for open-set object detection datasets. 
Notably, we are the first to introduce the image content utilization rate, which improves the comprehensiveness of 
dataset quality assessment.

We develop an automated annotation enhancement method that improves both detection performance and training efficiency.

## Analysis of Common Annotation Problems
We found that low-quality OSOD datasets often exhibit several common issues.
<img src="apweb2025/analysis_of_common_annotation_problems.jpg">

## Evaluation Metrics
We quantified the issues described above and proposed simple, elegant, and efficient evaluation metrics: 
category mislabeling rate, bbox offset rate, bbox redundancy rate, and image content utilization rate.
### Category Mislabeling Rate
To calculate the bbox category mislabeling rate, the key is to determine whether the image region and the assigned 
label semantically match. The calculation method is as follows:
<img src="apweb2025/category_mislabeling_rate.jpg">

### Bbox Offset Rate
To calculate the bbox offset rate, the bboxes from the reference model serve as pseudo ground truth, with the Hungarian 
algorithm used to establish a one-to-one correspondence between annotated and reference boxes. By constructing IoU-based 
cost matrices for each category, optimal matches within categories are determined. Subsequently, the bbox offset for each matched
pair is computed based on the inverse IoU, leading to the derivation of imagelevel bbox offsets and ultimately the 
dataset-level bbox offset rate by averaging image-level offsets across the entire dataset. The specific calculation is as follows:
<img src="apweb2025/bbox_offset_rate.jpg">

### Bbox Redundancy Rate
To quantify the bbox redundancy issue, we design a redundancy rate metric based on the Non-Maximum Suppression (NMS) 
principle. The specific calculation is as follows:
<img src="apweb2025/bbox_redundancy_rate.png">

### Image Content Utilization Rate
Image content utilization rate is a dataset quality evaluation metric proposed for the first time in this paper. 
To quantify this, we refer to the text similarity matching strategy and the Hungarian matching strategy. 
The calculation method is as follows.
<img src="apweb2025/image_content_utilization_rate.png">


## Annotation Enhancement Method
we propose an annotation enhancement method for low-quality open-set object detection datasets based on an MLLM.
<img src="apweb2025/annotation_enhancement_method.jpg">

## Conclusion
For specific details on the method, please refer to our paper and code implementation.
