## **Summary of Key Components of the Tracking Architecture**

<p align="justify">
In the tracking system, object detection and object tracking happen together in one continuous process. 
First, an object detector like YOLO v11 looks at each video frame and finds all the objects. 
It draws bounding boxes around them to show their positions, assigns labels to identify what they are, and gives a confidence score showing how certain it is about each detection. 
Then, the Deep SORT tracker takes these detections and links them across frames to form continuous tracks for each object. 
It combines motion information and visual appearance features to decide which detection in the current frame belongs to which existing track. 
There are four main components described in the paper "Simple Online and Realtime Tracking with a Deep Association Metric" (Wojke et al., 2017)". They are as follows:
</p>

### **1. Track Handling and State Estimation**

In this component, we use Kalman Filters to predict the states of all tracked objects.  
Each object is represented by a state vector that includes its position, aspect ratio, height, and their velocities.  
The paper explicitly assumes a constant-velocity motion and linear observation model for all tracks.

$$
x = (u, v, \gamma, h, \dot{u}, \dot{v}, \dot{\gamma}, \dot{h})^\top
$$

- \(u, v\): center of the bounding box  
- \(\gamma\): aspect ratio (width / height)  
- \(h\): height of the box  
- dotted terms (\(\dot{u}, \dot{v}, \dot{\gamma}, \dot{h}\)): corresponding velocities

Each Kalman Filter predicts the next location of its corresponding object based on its motion in previous frames, and when a new measurement is available, it updates the prediction using that measurement.

The prediction and update equations are given below.

#### **Prediction step**
$$
x_{t|t-1} = F x_{t-1} + w_t
$$
$$
P_{t|t-1} = F P_{t-1} F^T + Q
$$

#### **Update step**
$$
K_t = P_{t|t-1} H^T (H P_{t|t-1} H^T + R)^{-1}
$$
$$
x_t = x_{t|t-1} + K_t (z_t - H x_{t|t-1})
$$
$$
P_t = (I - K_t H) P_{t|t-1}
$$

Here:  
- \(x_t\): current estimated state (position and velocity of the object)  
- \(x_{t|t-1}\): predicted state from the previous time step  
- \(P_t\): covariance matrix representing the uncertainty in the state estimate  
- \(F\): state transition matrix defined by the constant-velocity model  
- \(Q\): process noise covariance (model uncertainty)  
- \(H\): observation model (maps the predicted state to the measurement space)  
- \(R\): measurement noise covariance  
- \(K_t\): Kalman gain (how much to trust the measurement vs. prediction)  
- \(z_t\): measurement vector (the detected bounding box from the object detector)

If a detection (new observation from the object detector) is matched to a track (an existing object being followed over time), the corresponding Kalman Filter updates the track's position using that detection.  
If no matching detection is found, the filter continues predicting the object’s position for a few frames before the track is removed.  
New detections (unmatched observations) that do not correspond to any existing track are initialized as new ones.

### **2. Assignment Problem**

In this component, the tracker connects the predicted tracks from the previous step with the new detections in the current frame. The goal is to decide which detection belongs to which existing track so that the same object keeps its identity across frames.

To do this, a **cost matrix** is created, where each entry represents how well a detection matches a predicted track. The cost is computed using both motion and appearance information.  

For motion, the **Mahalanobis distance** is used to measure how close a detection is to the position predicted by the Kalman Filter:

$$
d^{(1)}(i, j) = (d_j - y_i)^\top S_i^{-1} (d_j - y_i)
$$

Here:  
- \(d_j\): position of detection \(j\)  
- \(y_i\): predicted position of track \(i\) from the Kalman Filter  
- \(S_i\): covariance matrix of track \(i\)

A smaller Mahalanobis distance means the detection fits well with the predicted track position.  

The binary variable \(b_{i,j}^{(1)} = 1\) if \(d^{(1)}(i, j)\) is below the motion threshold \(t^{(1)}\), and \(b_{i,j}^{(1)} = 0\) otherwise.  

In addition to motion, **appearance information** is also used.  
Each detection is passed through the appearance model (a neural network) to extract a feature vector that describes how the object looks.  
To compare a detection with an existing track, the minimum cosine distance between the detection’s feature and all stored features of that track is calculated:

$$
d^{(2)}(i, j) = \min \{ 1 - r_j^\top r_k^{(i)} \mid r_k^{(i)} \in \mathcal{R}_i \}
$$

Here:  
- \(r_j\): appearance feature vector of detection \(j\)  
- \(r_k^{(i)}\): stored appearance feature vector of track \(i\)  
- \(\mathcal{R}_i\): set of stored appearance features for track \(i\)

Similar to above, \(b_{i,j}^{(2)} = 1\) if \(d^{(2)}(i, j)\) is below the appearance threshold \(t^{(2)}\), and \(b_{i,j}^{(2)} = 0\) otherwise.

Finally, the total cost combines motion and appearance information:

$$
c_{i,j} = \lambda d^{(1)}(i, j) + (1 - \lambda) d^{(2)}(i, j)
$$

where \(\lambda\) controls the importance of motion vs. appearance (set between 0 and 1).

We combine both admissible conditions and ensure that only pairs satisfying both motion and appearance constraints are kept. This is referred to as **gating**.

$$
b_{i,j} = b_{i,j}^{(1)} \cdot b_{i,j}^{(2)}
$$

If \(b_{i,j} = 0\), the corresponding detection–track pair is ignored during assignment.  
After this, the **Hungarian Algorithm** (*Explained below in the file*) is applied to the remaining pairs to find the best one-to-one matches between tracks and detections that minimize the total cost.  
This guarantees that each detection is assigned to at most one track and each track receives at most one detection.

### **3. Matching Cascade**

<p align="justify">
After computing the cost matrix and applying gating, the tracker performs the final data association step.  
This step decides which tracks get updated first, giving priority to those that have been recently seen.  
This is done using a matching cascade.

The idea behind the matching cascade is that tracks which were recently associated with a detection are usually more reliable than those that have not been matched for several frames.

Instead of matching all tracks at once, the algorithm processes them in order of how long ago they were last updated. For each level of the cascade, the tracker groups tracks based on how many frames have passed since they were last matched with a detection. It first selects tracks that were updated most recently and tries to assign them to the available detections using the Hungarian Algorithm and the cost matrix computed earlier. Once a detection is matched, it is removed from the pool before moving to the next, older group of tracks.

Once a detection is assigned, it is removed from the pool so it cannot be used again for other tracks. This continues until all tracks have been processed. This strategy reduces identity switches and ensures that recently active tracks get the best possible matches. It also helps maintain stable identities for objects that temporarily disappear and then reappear after a few frames.
</p>

### **4. Deep Appearance Descriptor**

This component adds visual information to help associate detections with existing tracks.  
A convolutional neural network (CNN) is used to extract a fixed-length feature vector for every detection, describing how the object looks.  

In the paper, a wide residual network trained on a large-scale person re-identification dataset (with over one million pedestrian images) was used to generate a 128-dimensional feature vector for each image.  

When a new detection appears, its feature is compared with the stored features of each track using cosine distance:
$$
d^{(2)}(i, j) = \min \{ 1 - r_j^\top r_k^{(i)} \mid r_k^{(i)} \in \mathcal{R}_i \}
$$
This measures how visually similar the new detection is to a past appearance of the track. Lower distance values indicate that the detection likely belongs to the same object.  

By using deep appearance features in addition to motion, the tracker can correctly maintain object identities even when they overlap, disappear briefly, or reappear after occlusion.

### **Hungarian Algorithm**

<p align="justify">
In the assignment problem, we discussed the use of the Hungarian Algorithm. Now, let's see how it works and how it solves the problem of matching detections and predictions efficiently.
</p>

<p align="justify">
The Hungarian Algorithm is used to minimize the total cost of assignment so that each detection is matched with at most one existing track and each track is matched with at most one detection. It ensures that the overall matching between tracks and detections is globally optimal.
</p>

#### **Mathematical Formulation**

To understand how the Hungarian Algorithm helps in Deep SORT, let's first see what we are trying to calculate. 

We already have a cost matrix from the assignment problem, where each entry \(C_{ij}\) represents the cost of matching detection \(j\) with predicted track \(i\). 

The goal of the algorithm is to find an assignment that minimizes the total cost across all possible detection–track pairs.

This can be written mathematically as:

$$
\min_{X} \sum_{i=1}^{m} \sum_{j=1}^{n} C_{ij} X_{ij}
$$

where \(X\) is a binary assignment matrix indicating which detections are matched with which tracks.  

The optimization is subject to the following one-to-one assignment constraints:

$$
\sum_{j=1}^{n} X_{ij} = 1 \quad \forall i, \qquad
\sum_{i=1}^{m} X_{ij} = 1 \quad \forall j
$$

and

$$
X_{ij} \in \{0, 1\}
$$

Here:  
- \(X_{ij} = 1\) means detection \(j\) is assigned to track \(i\)  
- \(X_{ij} = 0\) means detection \(j\) is not assigned to track \(i\)

These constraints ensure that each detection is matched to exactly one track and each track is matched to exactly one detection.

#### **Algorithm Steps**

<p align="justify">
The Hungarian Algorithm solves this optimization problem efficiently. It works by transforming the cost matrix until an optimal set of assignments can be found. The main steps are as follows:
</p>

1. **Subtract Row and Column Minimums:**  
   For every row and column, subtract the smallest element from all entries. This step ensures that every row and column contains at least one zero, simplifying the assignment problem.


2. **Cover All Zeros with Minimum Number of Lines:**  
   Draw the fewest possible horizontal or vertical lines needed to cover all zeros in the matrix. If the number of lines equals the number of rows (or columns), an optimal assignment is possible.

3. **Adjust Uncovered Elements:**  
   If the number of lines is less than the number of rows (or columns), subtract the smallest uncovered value from all uncovered elements and add it to the intersections of the lines. This step introduces new zeros, making it easier to find an optimal assignment.

  
4. **Find the Optimal Assignment:**  
   Once enough zeros are created, choose one zero per row and column such that no two selected zeros share the same row or column. These selected zeros correspond to the final assignments that minimize total cost.

<p align="justify">
These steps were first introduced by Harold W. Kuhn (1955) and later refined by James Munkres (1957).  
In the context of Deep SORT, these steps are implemented efficiently through the <code>scipy.optimize.linear_sum_assignment()</code> function, which internally executes the same optimization procedure to find the minimum-cost matching between tracks and detections.
</p>

**Now, in the Deep SORT algorithm, we also create a cost matrix.**  Hence, we employ the Hungarian Algorithm to match predicted object tracks with new detections efficiently based on this cost matrix that was introduced in the assignment problem.
  
The goal is to find the matching configuration that gives the smallest total cost across all detection–track pairs.  

As we saw earlier, the cost can be defined as:

$$
C_{ij} = \lambda \, d^{(1)}(i, j) + (1 - \lambda) \, d^{(2)}(i, j)
$$

where:  
- \( d^{(1)}(i, j) \): motion cost (for example, Mahalanobis distance between predicted and detected positions)  
- \( d^{(2)}(i, j) \): appearance cost (for example, cosine distance between visual embeddings)  
- \( \lambda \): weight that balances motion and appearance information  

The Hungarian Algorithm then finds the assignment between tracks and detections that minimizes the total cost.  


**In summary, the Hungarian Algorithm provides an efficient way to pair predicted tracks with new detections. It guarantees that the total assignment cost is minimal while maintaining one-to-one matching.**
