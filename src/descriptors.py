import cv2
import numpy as np
import os

def load_video(video_path):
    """
    Load video files and perform preprocessing.
    
    Args:
        video_path (str): The path to the video file
        
    Returns:
        video_data (np.ndarray): A uint8 array with the shape (Frames, Height, Width)
    """
    
    # check if the file exists
    if not os.path.exists(video_path):
        print(f"Error: File {video_path} not found.")
        return None

    # opening a Video with OpenCV
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return None

    frames = []

    # read video and store frames in memory
    while True:
        ret, frame = cap.read()
        if not ret:
            break  # reading complete or error

        # convert to grayscale
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        frames.append(gray_frame)

    # release the video capture object
    cap.release()

    # convert frames(list) into NumPy array
    # shape: (frames, height, width)
    video_data = np.array(frames, dtype=np.uint8)

    print(f"Successfully loaded: {video_path}")
    print(f"Shape: {video_data.shape} (F, H, W) | Type: {video_data.dtype}")
    
    return video_data

def extract_dense_trajectories(video_data, config):
    """
    Implement dense trajectory extraction.
    
    Args:
        video_data (np.ndarray): the (F, H, W) grayscale array representing the video frames
        
    Returns:
        final_trajectories (list): Contains all trajectory coordinate sequences of length 15.
                                  Each element has a shape of (15, 2), i.e., [(x1, y1), (x2, y2), ...]
    """
    num_frames, height, width = video_data.shape
    L = config["TRAJECTORY_LENGTH"]
    W = config["SAMPLING_STRIDE"]
    
    # store the completed 15-frame trajectories
    final_trajectories = []
    
    # list of currently active trajectories (those that are being tracked but haven't reached 15 frames yet)
    # list of np.ndarray, each with shape (current_length, 2)
    active_trajs = []

    # process each pair of consecutive frames to compute and update trajectories
    for t in range(num_frames - 1):
        prev_frame = video_data[t]
        curr_frame = video_data[t+1]

        # step 1: compute dense optical flow between prev_frame and curr_frame
        # compute dense optical flow using Farneback's method
        flow = cv2.calcOpticalFlowFarneback(
            prev_frame,   
            curr_frame,   
            None,         
            pyr_scale=0.5, # pyramid scale factor
            levels=3, # pyramid levels
            winsize=15, # window size
            iterations=3, # number of iterations at each pyramid level
            poly_n=5, # size of pixel neighborhood for polynomial expansion
            poly_sigma=1.2, # standard deviation of the Gaussian used to smooth derivatives
            flags=0 # no smoothing
        )
        
        # step 2: every L frames, sample new points to start new trajectories 
        if t % L == 0:
            # 1. create a mask to keep track of where we can sample new points
            mask = np.ones((height, width), dtype=np.uint8)
            
            # 2. mark the areas around existing active trajectories as occupied
            for traj_info in active_trajs:
                traj = traj_info[0]
                last_pt = traj[-1]
                ix, iy = int(round(last_pt[0])), int(round(last_pt[1]))
                
                # check if the point is within the image boundaries before marking
                if 0 <= ix < width and 0 <= iy < height:
                    # mark a small circle around the last point of the trajectory as occupied (0 in the mask)
                    cv2.circle(mask, (ix, iy), 1, 0, -1)

            # 3. compute the minimum eigenvalue of the gradient matrix (corner strength) for each pixel
            eig_image = cv2.cornerMinEigenVal(prev_frame, blockSize=3)
            thresh = config["MIN_EIGEN_THRESHOLD"] * eig_image.max()
            
            # 4. sample new points on a grid
            for y in range(W, height - W, W):
                for x in range(W, width - W, W):
                    # only sample if the mask allows and the corner strength is above the threshold
                    if mask[y, x] > 0 and eig_image[y, x] > thresh:
                        active_trajs.append((np.array([[x, y]], dtype=np.float32), t))

        # step 3: update existing trajectories
        new_active_trajs = []
        for traj, start_t in active_trajs:
            # obtain the last point of the trajectory
            last_pt = traj[-1]
            ix, iy = int(round(last_pt[0])), int(round(last_pt[1]))

            # check if the point is within the image boundaries
            if iy < 0 or iy >= height or ix < 0 or ix >= width:
                continue # out of bounds - discard this trajectory

            # obtain the flow vector at the last point's location
            dx, dy = flow[iy, ix]
            new_pt = np.array([last_pt[0] + dx, last_pt[1] + dy], dtype=np.float32)


            # check to filter out abnormal trajectories
            # 1. check abnormaly large displacement
            step_dist = np.sqrt(dx**2 + dy**2)
            total_dist = np.linalg.norm(new_pt - traj[0])
            if len(traj) > 1 and total_dist > 1e-6:
                if step_dist / total_dist > config["MAX_DISPLACEMENT"]:
                    continue # abnormal jump, discard this trajectory

            # append the new point to the trajectory
            updated_traj = np.vstack([traj, new_pt])
            
            # 2. check if the trajectory has reached the required length
            if len(updated_traj) == L:
                # compute the total displacement of the trajectory accross the 15 frames
                total_dist_15 = np.linalg.norm(updated_traj[-1] - updated_traj[0])

                if total_dist_15 < config["MIN_MOTION"]:
                    # trajectory has too little motion, discard 
                    continue 
                else:
                    # finished trajectory, add to final list
                    final_trajectories.append((updated_traj, start_t))
            else:
                # still active, keep tracking
                new_active_trajs.append((updated_traj, start_t))
        
        active_trajs = new_active_trajs

    print(f"Extraction done. Total trajectories: {len(final_trajectories)}")
    return final_trajectories

def compute_trajectory_shape_descriptor(trajectory):
    """
    compute the trajectory shape descriptor for a single trajectory.
    
    Args:
        trajectory (np.ndarray): shape (15, 2) array containing the (x, y) coordinates of the trajectory across 15 frames
        
    Returns:
        descriptor (np.ndarray): normalized 30-dimensional feature vector
    """
    # 1. compute the displacement vectors between consecutive points
    displacements = trajectory[1:] - trajectory[:-1]  # shape: (14, 2)

    # 2. add a zero displacement at the beginning to represent the initial position
    padding = np.array([[0, 0]], dtype=np.float32)
    displacements_30 = np.vstack([padding, displacements]) # shape: (15, 2)

    # 3. compute the total length of the trajectory (sum of step lengths)
    step_lengths = np.linalg.norm(displacements_30, axis=1)
    total_length = np.sum(step_lengths)

    # 4. normalize the displacements
    if total_length > 1e-6:
        normalized_displacements = displacements_30 / total_length
    else:
        # if the trajectory is too short, keep the original displacements without normalization
        normalized_displacements = displacements_30

    # 5. flatten into a 1D vector (concatenate normalized displacements)
    # (15, 2) -> (30,)
    descriptor = normalized_displacements.flatten()
    
    return descriptor

def extract_volume_around_trajectory(video_data, trajectory, start_frame_idx, config):
    """
    Extract a 32x32x15 spatio-temporal volume around a single trajectory.
    
    Args:
        video_data (np.ndarray): loaded video array with shape (Frames, Height, Width)
        trajectory (np.ndarray): coordinate sequence of the trajectory with shape (15, 2)
        start_frame_idx (int): index of the first frame in the video where the trajectory starts
        
    Returns:
        volume (np.ndarray): (15, 32, 32) array containing the spatio-temporal volume around the trajectory
        None: if the volume goes out of the image boundaries, skip this trajectory
    """
    N = config["SPATIAL_WINDOW_SIZE"]
    L = config["TRAJECTORY_LENGTH"]
    half_N = N // 2  # 16 pixels
    
    num_frames, height, width = video_data.shape
    
    # initialize the volume to store the extracted spatio-temporal patch
    volume = np.zeros((L, N, N), dtype=np.uint8)
    
    # extract the volume frame by frame
    for i in range(L):
        # 1. determine the current frame index and the integer coordinates of the trajectory point
        curr_frame_idx = start_frame_idx + i
        x, y = trajectory[i]
        ix, iy = int(round(x)), int(round(y))
        
        # 2. calculate the spatial window around the trajectory point
        y_min, y_max = iy - half_N, iy + half_N
        x_min, x_max = ix - half_N, ix + half_N
        
        # 3. check if the window goes out of the image boundaries
        if y_min < 0 or y_max > height or x_min < 0 or x_max > width:
            return None
        
        # 4. extract the image patch and store in the volume
        # caution: NumPy indexing is [y, x]
        volume[i] = video_data[curr_frame_idx, y_min:y_max, x_min:x_max]
        
    return volume

def extract_flow_volume_around_trajectory(video_flow, trajectory, start_frame_idx, config):
    """
    Extract a 32x32x15 spatio-temporal volume of optical flow around a single trajectory.

    Args:
        video_flow (np.ndarray): optical flow array for the entire video with shape (Frames-1, Height, Width, 2)
        trajectory (np.ndarray): trajectory coordinates with shape (15, 2)
        start_frame_idx (int): index of the first frame in the video where the trajectory starts
        
    Returns:
        flow_volume (np.ndarray): (15, 32, 32, 2) array containing the spatio-temporal patch of optical flow around the trajectory
        None: if the volume goes out of the image boundaries, skip this trajectory
    """
    N = config["SPATIAL_WINDOW_SIZE"]
    half_N = N // 2
    L = config["TRAJECTORY_LENGTH"]
    # frame index for optical flow is from 0 to num_frames-2, since flow is computed between t and t+1
    num_flow_frames = video_flow.shape[0]
    
    flow_volume = np.zeros((L, N, N, 2), dtype=np.float32)
    
    for i in range(L):
        curr_t = start_frame_idx + i
        # optical flow at time t corresponds to the motion from frame t to t+1, so we need to check if curr_t is within the valid range for flow
        check_t = min(curr_t, num_flow_frames - 1)
        
        x, y = trajectory[i]
        ix, iy = int(round(x)), int(round(y))
        
        y_min, y_max = iy - half_N, iy + half_N
        x_min, x_max = ix - half_N, ix + half_N
        
        if y_min < 0 or y_max > video_flow.shape[1] or x_min < 0 or x_max > video_flow.shape[2]:
            return None
            
        flow_volume[i] = video_flow[check_t, y_min:y_max, x_min:x_max]
        
    return flow_volume

def compute_hog_descriptor(volume):
    """
    Compute the HoG descriptor for a given spatio-temporal volume.
    
    Args:
        volume (np.ndarray): (15, 32, 32) array representing the spatio-temporal patch around a trajectory
        
    Returns:
        hog_desc (np.ndarray): 96-dimensional feature vector (12 tubes * 8 bins) after L2 normalization
    """
    L, H, W = volume.shape  # (15, 32, 32)
    
    # 1. compute the gradients (Gx, Gy) for each frame
    gx = np.zeros_like(volume, dtype=np.float32)
    gy = np.zeros_like(volume, dtype=np.float32)
    
    for i in range(L):
        # use Sobel operator to compute spatial gradients
        gx[i] = cv2.Sobel(volume[i], cv2.CV_32F, 1, 0, ksize=3)
        gy[i] = cv2.Sobel(volume[i], cv2.CV_32F, 0, 1, ksize=3)

    # 2. compute the gradient magnitude and orientation
    mag = np.sqrt(gx**2 + gy**2)
    angle = np.arctan2(gy, gx) + np.pi # angle range: [0, 2*pi]
    
    # 3. prepare the histograms
    # temporal 3 segments, spatial 2x2 grid, each block has 8 orientation bins
    histograms = np.zeros((3, 2, 2, 8), dtype=np.float32)
    
    # define the edges for temporal and spatial segmentation
    t_edges = [0, 5, 10, 15]   # temporal segments
    s_edges = [0, 16, 32]      # spatial segments (16x16)
    
    # 4. fill the histograms by iterating through the 12 tubes
    bin_size = (2 * np.pi) / 8  # each bin covers this range of angles
    
    for t in range(3): 
        for y in range(2):
            for x in range(2):
                # extract the current tube, size: 5 frames x 16 pixels x 16 pixels
                sub_mag = mag[t_edges[t]:t_edges[t+1], 
                              s_edges[y]:s_edges[y+1], 
                              s_edges[x]:s_edges[x+1]]
                sub_angle = angle[t_edges[t]:t_edges[t+1], 
                                  s_edges[y]:s_edges[y+1], 
                                  s_edges[x]:s_edges[x+1]]
                
                # compute the histogram for this tube
                # map angles to bin indices
                bin_indices = (sub_angle / bin_size).astype(int)
                bin_indices[bin_indices >= 8] = 7 # prevent overflow
                
                # weighted voting: sum the magnitudes of gradients that fall into each bin
                for b in range(8):
                    histograms[t, y, x, b] = np.sum(sub_mag[bin_indices == b])

    # 5. flatten the histograms into a 1D vector
    hog_desc = histograms.flatten() # (3*2*2*8) = 96
    
    # 6. L2 normalization to make the descriptor invariant to contrast and illumination changes
    norm = np.linalg.norm(hog_desc)
    if norm > 1e-6:
        hog_desc /= norm
        
    return hog_desc

def compute_hof_descriptor(flow_volume, config):
    """
    Compute the HoF descriptor for a given spatio-temporal volume of optical flow.
    
    Args:
        flow_volume (np.ndarray): (15, 32, 32, 2) array representing the spatio-temporal patch of optical flow around a trajectory
                                The last dimension 2 represents (dx, dy) of the optical flow
        
    Returns:
        hof_desc (np.ndarray): 108-dimensional feature vector (12 tubes * 9 bins) after L2 normalization
    """
    L, H, W, _ = flow_volume.shape # (15, 32, 32, 2)
    
    # 1. extract the horizontal and vertical displacements
    u = flow_volume[..., 0]
    v = flow_volume[..., 1]
    
    # 2. compute the magnitude and angle of the optical flow vectors
    mag = np.sqrt(u**2 + v**2)
    angle = np.arctan2(v, u) + np.pi # map angles to [0, 2*pi]
    
    # 3. prepare the histograms (3 temporal segments, 2x2 spatial grid, 9 bins)
    histograms = np.zeros((3, 2, 2, 9), dtype=np.float32)
    
    t_edges = [0, 5, 10, 15]
    s_edges = [0, 16, 32]
    bin_size = (2 * np.pi) / 8 
    
    # 4. fill the histograms by iterating through the 12 tubes
    for t in range(3):
        for y in range(2):
            for x in range(2):
                # extract the current tube, size: 5 frames x 16 pixels x 16 pixels
                sub_mag = mag[t_edges[t]:t_edges[t+1], 
                              s_edges[y]:s_edges[y+1], 
                              s_edges[x]:s_edges[x+1]]
                sub_angle = angle[t_edges[t]:t_edges[t+1], 
                                  s_edges[y]:s_edges[y+1], 
                                  s_edges[x]:s_edges[x+1]]
                
                # distinguish between motion and static pixels
                # create masks
                motion_mask = sub_mag >= config["HOF_THRESHOLD"]
                static_mask = sub_mag < config["HOF_THRESHOLD"]
                
                # A. handle motion pixels (vote into bins 0-7)
                # weight is the magnitude of the displacement (motion strength)
                if np.any(motion_mask):
                    moving_angles = sub_angle[motion_mask]
                    moving_mags = sub_mag[motion_mask]
                    
                    bin_indices = (moving_angles / bin_size).astype(int)
                    bin_indices[bin_indices >= 8] = 7 # 防止溢出
                    
                    for b in range(8):
                        histograms[t, y, x, b] = np.sum(moving_mags[bin_indices == b])
                
                # B. handle static pixels (vote into bin 8)
                # weight is also their magnitude
                histograms[t, y, x, 8] = np.sum(sub_mag[static_mask])

    # 5. flatten the histograms into a 1D vector
    hof_desc = histograms.flatten() # (3*2*2*9) = 108
    
    # 6. L2 normalization to make the descriptor invariant to contrast and illumination changes
    norm = np.linalg.norm(hof_desc)
    if norm > 1e-6:
        hof_desc /= norm
        
    return hof_desc

def _compute_gradient_histogram(volume_data):
    """
    Args:
        volume_data (np.ndarray): (15, 32, 32) array of a specific component (e.g., Gray intensity, Flow dx or Flow dy) for the spatio-temporal patch around a trajectory
        
    Returns:
        desc (np.ndarray): 96-dimensional normalized feature vector (12 tubes * 8 bins)
    """
    L, H, W = volume_data.shape # (15, 32, 32)
    
    # 1. compute spatial gradients (Gx, Gy) using Sobel operator
    # for MBH, these are gradients of the optical flow components
    gx = np.zeros_like(volume_data, dtype=np.float32)
    gy = np.zeros_like(volume_data, dtype=np.float32)
    for i in range(L):
        gx[i] = cv2.Sobel(volume_data[i], cv2.CV_32F, 1, 0, ksize=3)
        gy[i] = cv2.Sobel(volume_data[i], cv2.CV_32F, 0, 1, ksize=3)

    # 2. compute magnitude and orientation
    mag = np.sqrt(gx**2 + gy**2)
    angle = np.arctan2(gy, gx) + np.pi # range: [0, 2*pi]
    
    # 3. initialize histograms (3 temporal segments x 2x2 spatial grid x 8 orientation bins)
    histograms = np.zeros((3, 2, 2, 8), dtype=np.float32)
    t_edges = [0, 5, 10, 15]
    s_edges = [0, 16, 32]
    bin_size = (2 * np.pi) / 8
    
    # 4. fill the histograms by iterating through the 12 tubes
    for t in range(3):
        for y in range(2):
            for x in range(2):
                # Extract the 5x16x16 tube
                sub_mag = mag[t_edges[t]:t_edges[t+1], s_edges[y]:s_edges[y+1], s_edges[x]:s_edges[x+1]]
                sub_angle = angle[t_edges[t]:t_edges[t+1], s_edges[y]:s_edges[y+1], s_edges[x]:s_edges[x+1]]
                
                # Map angles to bin indices [0-7]
                bin_indices = (sub_angle / bin_size).astype(int)
                bin_indices[bin_indices >= 8] = 7
                
                # Sum magnitudes into corresponding bins
                for b in range(8):
                    histograms[t, y, x, b] = np.sum(sub_mag[bin_indices == b])

    # 5. flatten to 96-dim vector and apply L2 normalization
    desc = histograms.flatten()
    norm = np.linalg.norm(desc)
    if norm > 1e-6:
        desc /= norm
    return desc

def compute_mbh_descriptor(flow_volume):
    """
    Compute MBH by taking spatial derivatives of the horizontal and vertical optical flow components separately.
    
    Args:
        flow_volume (np.ndarray): (15, 32, 32, 2) array representing the optical flow patch (dx, dy)
        
    Returns:
        mbh_x (np.ndarray): 96-dimensional MBHx feature vector
        mbh_y (np.ndarray): 96-dimensional MBHy feature vector
    """
    
    # extract u (horizontal) and v (vertical) flow components
    u_volume = flow_volume[..., 0] # (15, 32, 32)
    v_volume = flow_volume[..., 1] # (15, 32, 32)
    
    # compute MBHx: Gradient histograms of the horizontal flow component
    mbh_x = _compute_gradient_histogram(u_volume)
    
    # compute MBHy: Gradient histograms of the vertical flow component
    mbh_y = _compute_gradient_histogram(v_volume)
    
    return mbh_x, mbh_y

def compute_video_descriptors(video_data):
    """
    Compute the combined descriptors for all valid trajectories in the video.
    
    Args:
        video_data (np.ndarray): (F, H, W) grayscale array representing the video frames
        
    Returns:
        video_matrix (np.ndarray): shape (num_trajectories, 426) array, N is the number of valid trajectories, 426 = 30 (shape) + 96 (HoG) + 108 (HoF) + 96 (MBHx) + 96 (MBHy)
    """
    num_frames, height, width = video_data.shape
    
    # step 1: pre-compute dense optical flow for the entire video
    print("Pre-computing dense optical flow for the whole video...")
    video_flow = np.zeros((num_frames - 1, height, width, 2), dtype=np.float32)
    for t in range(num_frames - 1):
        video_flow[t] = cv2.calcOpticalFlowFarneback(
            video_data[t], video_data[t+1], None, 
            0.5, 3, 15, 3, 5, 1.2, 0
        )

    # step 2: extract dense trajectories using the pre-computed optical flow
    print("Extracting trajectories...")
    traj_info_list = extract_dense_trajectories(video_data)
    
    final_descriptors = []

    # step 3: for each trajectory, compute the shape descriptor and the spatio-temporal descriptors (HoG, HoF, MBH)
    print(f"Processing {len(traj_info_list)} trajectories...")
    for traj, start_t in traj_info_list:
        
        # 1. compute the trajectory shape descriptor
        shape_desc = compute_trajectory_shape_descriptor(traj)
        
        # 2. extract the spatio-temporal volumes around the trajectory for both grayscale and optical flow data
        gray_vol = extract_volume_around_trajectory(video_data, traj, start_t)
        flow_vol = extract_flow_volume_around_trajectory(video_flow, traj, start_t)
        
        # if the volume extraction fails (e.g., goes out of bounds), skip this trajectory
        if gray_vol is None or flow_vol is None:
            continue

        # 3. compute the HoG, HoF, and MBH descriptors from the extracted volumes
        hog_desc = compute_hog_descriptor(gray_vol)       # 96 dimensions
        hof_desc = compute_hof_descriptor(flow_vol)       # 108 dimensions
        mbh_x, mbh_y = compute_mbh_descriptor(flow_vol)  # 96+96=192 dimensions
        
        # 4. combine all descriptors into a single feature vector for this trajectory
        # 30 + 96 + 108 + 96 + 96 = 426
        combined_feat = np.concatenate([
            shape_desc, 
            hog_desc, 
            hof_desc, 
            mbh_x, 
            mbh_y
        ])
        
        final_descriptors.append(combined_feat)

    # convert the list of descriptors into a NumPy array
    if len(final_descriptors) == 0:
        return np.array([]).reshape(0, 426)
        
    video_matrix = np.stack(final_descriptors).astype(np.float32)
    print(f"Video feature extraction complete. Shape: {video_matrix.shape}")
    
    return video_matrix
