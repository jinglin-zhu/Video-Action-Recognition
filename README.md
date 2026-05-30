# Video Action Recognition using Dense Trajectories

This project implements a classical video action recognition pipeline based on the paper **"Dense trajectories and motion boundary descriptors for action recognition" (H. Wang et al., 2013)**.

## Performance
- **Test Accuracy:** 97.78% on UCF-3 subset.
- **Classes:** UnevenBars, VolleyballSpiking, TrampolineJumping.

## Pipeline
1. **Dense Trajectory Extraction:** Tracking points using Farnebäck Optical Flow.
2. **Feature Computation:** 426D descriptors combining Trajectory Shape, HoG, HoF, and MBH.
3. **Representation:** Fisher Vector encoding with PCA (64D) and GMM (K=64).
4. **Classification:** Linear SVM.

### Confusion Matrix
The following table shows the classification results on the test set (45 videos total). Rows represent the ground truth labels, while columns represent the model's predictions.

| Actual \ Predicted | UnevenBars | VolleyballSpiking | TrampolineJumping |
| :--- | :---: | :---: | :---: |
| **UnevenBars** | **15** | 0 | 0 |
| **VolleyballSpiking** | 1 | **14** | 0 |
| **TrampolineJumping** | 0 | 0 | **15** |

**Overall Accuracy:** 97.78%

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Place your videos in the `data/` folder.
3. Run the pipeline: `python src/main.py`

## References

[1] Heng Wang, Alexander Kläser, Cordelia Schmid, Cheng-Lin Liu. **Dense trajectories and motion boundary descriptors for action recognition**. *International Journal of Computer Vision*, 2013, 103 (1), pp.60-79. [Read Paper](https://hal.inria.fr/hal-00803241/document)

## Author
- **Jinglin Zhu** - [GitHub Profile](https://github.com/partner-username) - *Implementation, Evaluation, and Documentation*
- This project was developed as part of the **Video Analytics (SS26)** course at the **University of Tübingen**.

## Disclaimer
This is a re-implementation of the classic dense trajectory pipeline. All rights to the original algorithm belong to the respective authors of the papers cited above.
