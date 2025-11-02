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

<p align="justify">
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
</p>

### **2. Assignment Problem**

<p align="justify">
In this component, the tracker connects the predicted tracks from the previous step with the new detections in the current frame.  
The goal is to decide which detection belongs to which existing track so that the same object keeps its identity across frames.

To do this, a **cost matrix** is created, where each entry represents how well a detection matches a predicted track.  
The cost is computed using both motion and appearance information.  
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
After this, the **Hungarian Algorithm** is applied to the remaining pairs to find the best one-to-one matches between tracks and detections that minimize the total cost.  
This guarantees that each detection is assigned to at most one track and each track receives at most one detection.
</p>

### **3. Matching Cascade**

<p align="justify">
After computing the cost matrix and applying gating, the tracker performs the final data association step.  
This step decides which tracks get updated first, giving priority to those that have been recently seen.  
This is done using a matching cascade.

The idea behind the matching cascade is that tracks which were recently associated with a detection are usually more reliable than those that have not been matched for several frames.

Instead of matching all tracks at once, the algorithm processes them in order of how long ago they were last updated. For each level of the cascade, the tracker groups tracks based on how many frames have passed since they were last matched with a detection. It first selects tracks that were updated most recently and tries to assign them to the available detections using the Hungarian Algorithm and the cost matrix computed earlier. Once a detection is matched, it is removed from the pool before moving to the next, older group of tracks.

Once a detection is assigned, it is removed from the pool so it cannot be used again for other tracks. This continues until all tracks have been processed.

This strategy reduces identity switches and ensures that recently active tracks get the best possible matches.  
It also helps maintain stable identities for objects that temporarily disappear and then reappear after a few frames.
</p>

### **4. Deep Appearance Descriptor**

<p align="justify">
This component adds visual information to help associate detections with existing tracks.  
A convolutional neural network (CNN) is used to extract a fixed-length feature vector for every detection, describing how the object looks.  
In the paper, a wide residual network trained on a large-scale person re-identification dataset (with over one million pedestrian images) was used to generate a 128-dimensional feature vector for each image.  

When a new detection appears, its feature is compared with the stored features of each track using cosine distance:

$$
d^{(2)}(i, j) = \min \{ 1 - r_j^\top r_k^{(i)} \mid r_k^{(i)} \in \mathcal{R}_i \}
$$

This measures how visually similar the new detection is to a past appearance of the track. Lower distance values indicate that the detection likely belongs to the same object.  

By using deep appearance features in addition to motion, the tracker can correctly maintain object identities even when they overlap, disappear briefly, or reappear after occlusion.
</p>