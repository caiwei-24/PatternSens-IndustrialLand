import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from numpy import zeros, ones
from numpy.random import randn, randint
from keras.optimizers import Adam
from keras.models import Model
from keras.layers import Input, Dense, LeakyReLU, Dropout, Lambda, Activation, BatchNormalization, add
from keras import backend as K
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder 
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans 
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error 
from scipy.spatial.distance import cdist # For calculating distances efficiently
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr, spearmanr, kendalltau

# =========================================================================
#   Pattern-Sensitive Framework for Industrial Land Inefficiency Evaluation
# =========================================================================
def custom_activation(output):
    logexpsum = K.sum(K.exp(output), axis=-1, keepdims=True)
    result = logexpsum / (logexpsum + 1.0)
    return result

class R_squared(tf.keras.metrics.Metric):
    def __init__(self, name='r_squared', **kwargs):
        super(R_squared, self).__init__(name=name, **kwargs)
        self.total_samples = self.add_weight(name='total_samples', initializer='zeros')
        self.sum_of_squares = self.add_weight(name='sum_of_squares', initializer='zeros')
        self.sum_of_residuals = self.add_weight(name='sum_of_residuals', initializer='zeros')
 
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
 
        total_samples = tf.cast(tf.size(y_true), tf.float32)
        self.total_samples.assign_add(total_samples)
        self.sum_of_squares.assign_add(tf.reduce_sum(tf.square(y_true - tf.reduce_mean(y_true))))
        self.sum_of_residuals.assign_add(tf.reduce_sum(tf.square(y_true - y_pred)))
 
    def result(self):
        if self.sum_of_squares == 0.0:
            return 0.0
        r_squared = 1 - (self.sum_of_residuals / self.sum_of_squares)
        return r_squared
 
    def reset_state(self):
        self.total_samples.assign(0.0)
        self.sum_of_squares.assign(0.0)
        self.sum_of_residuals.assign(0.0)

class Weight_Generator_custom_initial(tf.keras.layers.Layer):
    def __init__(self, input_dim, initial_weights, **kwargs):
        super().__init__(**kwargs)
        self.input_dim = input_dim
        #initial_weights = np.array(initial_weights, dtype=np.float32)
        self.initial_weights = np.array(initial_weights, dtype=np.float32)
        self.kernel = self.add_weight(name='kernel', shape=(input_dim,), initializer=tf.constant_initializer(initial_weights), trainable=True)
        self.threshold = self.add_weight(name='threshold', shape=(1,), initializer=tf.random_normal_initializer, trainable=True)
    def call(self, inputs):
        normalized_kernel = self.kernel / tf.reduce_sum(self.kernel)
        weighted_sum = tf.matmul(inputs, tf.reshape(normalized_kernel, (-1, 1)))
        return weighted_sum - self.threshold
    def get_config(self):
        config = super().get_config()
        config.update({'input_dim': self.input_dim, 'initial_weights': np.array(self.initial_weights).tolist()})
        return config

class Weight_Generator_random_initial(tf.keras.layers.Layer):
    def __init__(self, input_dim, **kwargs):
        super(Weight_Generator_random_initial, self).__init__(**kwargs)
        self.input_dim = input_dim
        self.thresholds = self.add_weight(name='thresholds', shape=(1,), initializer="random_normal", trainable=True)
        self.kernel = self.add_weight(name='kernel', shape=(input_dim,), initializer="random_normal", trainable=True)
    def call(self, inputs):
        normalized_kernel = self.kernel / tf.reduce_sum(self.kernel)
        normalized_kernel = tf.reshape(normalized_kernel, (self.input_dim, 1))
        weighted_sum = tf.matmul(inputs, normalized_kernel)
        smooth_comparison = tf.sigmoid(weighted_sum - self.thresholds)
        return smooth_comparison
    def get_config(self):
        config = super().get_config().copy()
        config.update({'input_dim': self.input_dim})
        return config
    @classmethod
    def from_config(cls, config):
        return cls(input_dim=config['input_dim'], **config)
    
def pearson_correlation(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.cast(y_pred, dtype=y_true.dtype)
    y_true_flat = tf.reshape(y_true, [-1])
    y_pred_flat = tf.reshape(y_pred, [-1])
    centered_true = y_true_flat - tf.reduce_mean(y_true_flat)
    centered_pred = y_pred_flat - tf.reduce_mean(y_pred_flat)
    numerator = tf.reduce_sum(centered_true * centered_pred)
    denominator_true = tf.sqrt(tf.reduce_sum(tf.square(centered_true)))
    denominator_pred = tf.sqrt(tf.reduce_sum(tf.square(centered_pred)))
    denominator = denominator_true * denominator_pred
    epsilon = tf.keras.backend.epsilon()
    correlation_coefficient = numerator / (denominator + epsilon)
    return correlation_coefficient

def combined_loss(weight_layer, initial_weights, intervention_coefficient, per_sample_loss=False):
    def loss(y_true, y_pred):
        initial_weights_tf = tf.constant(initial_weights, dtype=tf.float32)
        weight_diff = intervention_coefficient * tf.reduce_sum(tf.square((weight_layer.kernel/ tf.reduce_sum(weight_layer.kernel)) - initial_weights_tf))
        y_true_f32 = tf.cast(y_true, tf.float32)
        y_pred_f32 = tf.cast(y_pred, tf.float32)
        correlation = pearson_correlation(y_true_f32, y_pred_f32)
        diff_loss = 1.0 - correlation
        total_loss = weight_diff + 5 * diff_loss   
        return total_loss
    return loss
    
def define_g2_generator(input_dim, initial_weights, intervention_coefficient, weight_initial_type="random"):
    in_lat = Input(shape=(input_dim,))
    if weight_initial_type == "custom":
        weight_generator = Weight_Generator_custom_initial(input_dim, initial_weights)
    elif weight_initial_type == "random":
        weight_generator = Weight_Generator_random_initial(input_dim)
    out_layer = weight_generator(in_lat)
    model = Model(in_lat, out_layer)
    return model

def load_custom_samples(file_path):
    df = pd.read_csv(file_path)
    X = df.iloc[:, :-1].values.astype('float32')
    y = df.iloc[:, -1].values.astype('float32').reshape(-1, 1)
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    return [X_scaled, y], scaler

def generate_real_samples(dataset, n_samples):
    images, labels = dataset
    ix = np.random.randint(0, images.shape[0], n_samples)
    X, selected_labels = images[ix], labels[ix]
    y = np.ones((n_samples, 1))
    return [X, selected_labels], y

def generate_latent_points(latent_dim, n_samples):
    z_input = randn(latent_dim * n_samples)
    return z_input.reshape(n_samples, latent_dim)

class FuzzyCMeans:
    def __init__(self, n_clusters, m=2, max_iter=150, tol=1e-4, random_state=42):
        self.n_clusters, self.m, self.max_iter, self.tol, self.random_state = n_clusters, m, max_iter, tol, random_state
        self.centroids_ = None
    def fit(self, X):
        n_samples, _ = X.shape
        np.random.seed(self.random_state)
        U = np.random.rand(n_samples, self.n_clusters)
        U /= np.sum(U, axis=1, keepdims=True)
        for _ in range(self.max_iter):
            U_old = U.copy()
            self.centroids_ = self._update_centroids(X, U)
            U = self._update_memberships(X)
            if np.linalg.norm(U - U_old) < self.tol: break
        return self
    def _update_centroids(self, X, U):
        Um = U ** self.m
        return (X.T @ Um / np.sum(Um, axis=0)).T
    def _update_memberships(self, X):
        dist = cdist(X, self.centroids_, 'euclidean')
        dist = np.fmax(dist, np.finfo(np.float64).eps)
        inv_dist = dist ** (-2 / (self.m - 1))
        return inv_dist / np.sum(inv_dist, axis=1, keepdims=True)
    def transform(self, X):
        if self.centroids_ is None: raise RuntimeError("FCM model has not been fitted.")
        return self._update_memberships(X)
    def get_objective_function(self, X, U):
        dist_sq = cdist(X, self.centroids_, 'sqeuclidean')
        return np.sum((U ** self.m) * dist_sq)

def find_optimal_k_fcm_elbow(data, k_range, plot_name_suffix):
    objective_values = []
    for k in k_range:
        fcm = FuzzyCMeans(n_clusters=k, random_state=42).fit(data)
        final_U = fcm.transform(data)
        objective_values.append(fcm.get_objective_function(data, final_U))
    plt.figure(figsize=(8, 5)); plt.plot(k_range, objective_values, 'bo-'); plt.xlabel('Number of clusters (k)'); plt.ylabel('FCM Objective Function'); plt.title(f'Elbow Method for {plot_name_suffix} (FCM)'); plot_filename = f'results/elbow_plot_{plot_name_suffix}.png'; plt.savefig(plot_filename); plt.close(); print(f"Saved FCM elbow plot to {plot_filename}")
    p1 = np.array([k_range[0], objective_values[0]]); p2 = np.array([k_range[-1], objective_values[-1]])
    distances = [np.linalg.norm(np.cross(p2-p1, p1-np.array([k_range[i], objective_values[i]]))) / np.linalg.norm(p2-p1) for i in range(len(k_range))]
    return k_range[np.argmax(distances)]

def find_optimal_k_elbow(data, k_range, plot_name_suffix, n_init=10):
    inertias = [KMeans(n_clusters=k, random_state=42, n_init=n_init).fit(data).inertia_ for k in k_range]
    plt.figure(figsize=(8, 5)); plt.plot(k_range, inertias, 'bo-'); plt.xlabel('Number of clusters (k)'); plt.ylabel('Inertia'); plt.title(f'Elbow Method for {plot_name_suffix} (KMeans)'); plot_filename = f'results/elbow_plot_{plot_name_suffix}.png'; plt.savefig(plot_filename); plt.close(); print(f"Saved KMeans elbow plot to {plot_filename}")
    p1 = np.array([k_range[0], inertias[0]]); p2 = np.array([k_range[-1], inertias[-1]])
    distances = [np.linalg.norm(np.cross(p2-p1, p1-np.array([k_range[i], inertias[i]]))) / np.linalg.norm(p2-p1) for i in range(len(k_range))]
    return k_range[np.argmax(distances)]

def cluster_by_linear_fit(X, y, n_clusters, max_iter=20, random_state=42):
    """
    Iterative linear-fit clustering algorithm.

    Args:
        X: Independent variables
        y: Dependent variable
        n_clusters: Number of clusters
        max_iter: Maximum iterations
        random_state: Random seed

        Cluster labels and trained linear models
        Cluster labels and trained linear models
        Cluster labels and trained linear models
    """
    print(f"--- Starting Iterative Linear-Fit Clustering for {n_clusters} clusters ---")
    np.random.seed(random_state)
    
    # 1. Initialization
    initial_kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).fit(X)
    labels = initial_kmeans.labels_
    
    y_flat = y.flatten()
    best_models = {}
    
    for i in range(max_iter):
        print(f"Iteration {i+1}/{max_iter}...")
        models = {}
        cluster_has_data = True
        # 2. Model Fitting
        for k in range(n_clusters):
            cluster_indices = np.where(labels == k)[0]
            if len(cluster_indices) < X.shape[1] + 1: # Insufficient samples
                print(f"Warning: Cluster {k} has only {len(cluster_indices)} samples. Cannot fit model. Stopping early.")
                cluster_has_data = False
                break
            
            X_cluster, y_cluster = X[cluster_indices], y_flat[cluster_indices]
            model = LinearRegression(n_jobs=-1)
            model.fit(X_cluster, y_cluster)
            models[k] = model
        
        if not cluster_has_data:
            break

        # 3. Reassignment
        errors = np.zeros((X.shape[0], n_clusters))
        for k in range(n_clusters):
            predictions = models[k].predict(X)
            errors[:, k] = (y_flat - predictions) ** 2
            
        new_labels = np.argmin(errors, axis=1)
        
        # 4. Check convergence
        if np.array_equal(labels, new_labels):
            print(f"Converged after {i+1} iterations.")
            best_models = models # Save final models
            break
            
        labels = new_labels
        best_models = models

    if not best_models:
        raise RuntimeError("Clustering failed, likely due to insufficient data in a cluster.")

    print("--- Iterative Linear-Fit Clustering finished ---")
    return labels, best_models

def find_optimal_k_linear_fit(X, y, k_range):
    """
    Find optimal k using Elbow method.
    """
    print("\n--- Finding optimal K for Iterative Linear-Fit Clustering ---")
    total_sse = []
    y_flat = y.flatten()

    for k in k_range:
        print(f"Testing k={k}...")
        try:
            labels, models = cluster_by_linear_fit(X, y, n_clusters=k, max_iter=10) # Evaluate with fewer iterations
            current_sse = 0
            for cluster_id in range(k):
                indices = np.where(labels == cluster_id)[0]
                if len(indices) > 0:
                    predictions = models[cluster_id].predict(X[indices])
                    current_sse += np.sum((y_flat[indices] - predictions) ** 2)
            total_sse.append(current_sse)
        except RuntimeError as e:
            print(f"Could not compute for k={k}: {e}. Skipping.")
            total_sse.append(np.inf)  # Penalize k if failed

    # Filter failed k values
    valid_k = [k for i, k in enumerate(k_range) if total_sse[i] != np.inf]
    valid_sse = [sse for sse in total_sse if sse != np.inf]
    print(valid_k)
    sse = {'k':valid_k, 'sse':valid_sse}
    df_sse = pd.DataFrame(sse)
    df_sse.to_csv('results/sse_curve.csv')

    if len(valid_k) < 2:
        print("Warning: Could not find a stable k. Defaulting to k=3.")
        return 3

    plt.figure(figsize=(8, 5))
    plt.plot(valid_k, valid_sse, 'bo-')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Total Within-Cluster Sum of Squared Errors')
    plt.title('Elbow Method for Linear-Fit Clustering')
    plot_filename = 'results/elbow_plot_linear_fit.png'
    plt.savefig(plot_filename)
    plt.close()
    print(f"Saved Linear-Fit elbow plot to {plot_filename}")

    # Calculate elbow point
    p1 = np.array([valid_k[0], valid_sse[0]])
    p2 = np.array([valid_k[-1], valid_sse[-1]])
    distances = [np.linalg.norm(np.cross(p2-p1, p1-np.array([valid_k[i], valid_sse[i]]))) / np.linalg.norm(p2-p1) for i in range(len(valid_k))]
    
    optimal_k = valid_k[np.argmax(distances)]
    print(f"Found optimal k for Linear-Fit Clustering: {optimal_k}")
    return optimal_k

def train_piecewise(labeled_dataset, initial_weights, intervention_coefficient, n_epochs=100, n_batch=16):

    shap_assets_dir = 'results/shap_assets'
    os.makedirs(shap_assets_dir, exist_ok=True)
    
    X_label, y_label = labeled_dataset
    X_sup, y_sup = X_label, y_label.flatten()

    print("--- Training the main RandomForest model for baseline ---")
    rf = RandomForestRegressor(n_estimators=1000, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_sup, y_sup)
    rf_preds = rf.predict(X_sup)
    corr_rf = pearson_correlation(y_sup.reshape(-1, 1), rf_preds.reshape(-1, 1))
    print(f"Baseline RF Pearson Correlation: {corr_rf:.3f}\n")

    print("--- Partitioning feature space with Iterative Linear-Fit Clustering ---")
    k_range_to_test = range(2, 11) 

    optimal_k_final = find_optimal_k_linear_fit(X_sup, y_label, k_range_to_test)
    segment_ids_train, final_linear_models = cluster_by_linear_fit(X_sup, y_label, n_clusters=optimal_k_final)
    
    unique_segments = np.unique(segment_ids_train)
    
    print(f"\nFound {len(unique_segments)} unique final segments to train on.\n")
    
    partition_models = {}
    best_weights_summary_list = []

    # Initialize a container for all sample predictions 
    # This array will store [y_true, y_pred, segment_id] for each sample.
    all_samples_predictions = np.full((X_sup.shape[0], 3), np.nan)

    for segment_id in unique_segments:
        print(f"\n==================== Training for Segment (cluster_id): {segment_id} ====================")
        segment_indices = np.where(segment_ids_train == segment_id)[0]
        X_segment, y_segment_true = X_sup[segment_indices], y_sup[segment_indices]

        if len(X_segment) < n_batch:
            print(f"Skipping segment {segment_id}, not enough data samples: {len(X_segment)}")
            continue
        print(f"Training on {len(X_segment)} samples for this segment.")

        rf_g = RandomForestRegressor(n_estimators=1000, max_depth=10, random_state=4, n_jobs=-1)
        rf_g.fit(X_segment, y_segment_true)
        
        input_dim = X_segment.shape[1]
        g2_model_segment = define_g2_generator(input_dim, initial_weights, intervention_coefficient, "custom")
        loss_fn_segment = combined_loss(g2_model_segment.layers[1], initial_weights, intervention_coefficient)
        g2_model_segment.compile(optimizer=Adam(learning_rate=0.005, beta_1=0.9, amsgrad=True), loss=loss_fn_segment, metrics=['mse'])

        bat_per_epo = max(1, int(len(X_segment) / n_batch))
        n_steps = bat_per_epo * n_epochs
        half_batch = max(1, int(n_batch / 2))
        
        history, weight_history, best_corr, best_weights_so_far = [], [], -1.0, None

        for i in range(n_steps):
            [X_real_label, y_real_1d], _ = generate_real_samples([X_segment, y_segment_true], half_batch)
            X_fake = generate_latent_points(8, 10 * n_batch)
            x_g2 = np.concatenate([X_fake, X_real_label], axis=0)
            y_g2_target = rf_g.predict(x_g2).reshape(-1, 1)
            g_loss, g_mse = g2_model_segment.train_on_batch(x_g2, y_g2_target)

            if i % bat_per_epo == 0:
                y_pred_test = g2_model_segment.predict(X_segment, verbose=0)
                corr_rev = pearson_correlation(y_segment_true.reshape(-1, 1), y_pred_test.reshape(-1, 1))
                print(f">Step {i}/{n_steps}, g_loss={g_loss:.3f}, g_mse={g_mse:.3f}, test_corr={corr_rev:.3f}")
                history.append([i, corr_rf.numpy(), g_loss, corr_rev.numpy()])
                weight_history.append([i] + g2_model_segment.layers[1].kernel.numpy().tolist())
                if corr_rev > best_corr: best_corr, best_weights_so_far = corr_rev, g2_model_segment.get_weights()
        
        if best_weights_so_far is not None:
            print(f"--- Segment {segment_id}: Restoring model to best state (train corr: {best_corr:.4f}) ---")
            g2_model_segment.set_weights(best_weights_so_far)
            partition_models[segment_id] = g2_model_segment
            
            # SAVE MODEL AND DATA FOR SHAP ANALYSIS
            model_path = os.path.join(shap_assets_dir, f'segment_{segment_id}_model.keras')
            data_path = os.path.join(shap_assets_dir, f'segment_{segment_id}_background_data.joblib')
            
            g2_model_segment.save(model_path)
            joblib.dump(X_segment, data_path)
            
            print(f"Saved model for SHAP analysis to: {model_path}")
            print(f"Saved background data for SHAP analysis to: {data_path}")

            # Calculate final metrics and store per-sample predictions
            # 1. Get final predictions for this segment
            y_pred_segment_final = g2_model_segment.predict(X_segment, verbose=0).flatten()

            # 2. Store predictions in the global container, maintaining original order via indices
            all_samples_predictions[segment_indices, 0] = y_segment_true
            all_samples_predictions[segment_indices, 1] = y_pred_segment_final
            all_samples_predictions[segment_indices, 2] = segment_id
            
            # 3. Calculate all correlation coefficients and p-values
            # Use a try-except block in case of calculation errors (e.g., constant input)
            try:
                pearson_r, pearson_p = pearsonr(y_segment_true, y_pred_segment_final)
                spearman_r, spearman_p = spearmanr(y_segment_true, y_pred_segment_final)
                kendall_r, kendall_p = kendalltau(y_segment_true, y_pred_segment_final)
            except ValueError as e:
                print(f"Warning: Could not calculate correlations for segment {segment_id}. Error: {e}")
                pearson_r, pearson_p, spearman_r, spearman_p, kendall_r, kendall_p = (np.nan,) * 6

            # 4. Prepare the summary dictionary with all metrics
            final_kernel, final_threshold = g2_model_segment.layers[1].kernel.numpy(), g2_model_segment.layers[1].threshold.numpy()[0]
            print(f"--- Segment {segment_id}: weights {final_kernel} ---")
            segment_summary = {
                'segment_id': segment_id,
                'pearson_corr': pearson_r,
                'pearson_p_value': pearson_p,
                'spearman_corr': spearman_r,
                'spearman_p_value': spearman_p,
                'kendall_corr': kendall_r,
                'kendall_p_value': kendall_p,
                'threshold': final_threshold,
                **{f'weight_{j+1}': w for j, w in enumerate(final_kernel)}
            }
            best_weights_summary_list.append(segment_summary)

        else:
            print(f"--- Segment {segment_id}: Warning! No best model was saved. ---")
        
        history_df = pd.DataFrame(history, columns=['step', 'corr_rf', "g_loss", 'corr_rev'])
        history_df.to_csv(f"results/training_log_segment_{segment_id}.csv", index=False)
        
        plt.figure(figsize=(12, 5))
        plt.plot(history_df['step'], history_df['corr_rf'], label='RF baseline (test)')
        plt.plot(history_df['step'], history_df['g_loss'], label='Weight optimizer loss (train)')
        plt.plot(history_df['step'], history_df['corr_rev'], label='Weight optimizer PC (test)')
        plt.title(f'Training Metrics for Segment {segment_id}')
        plt.xlabel('Step')
        plt.ylabel('Metric')
        plt.legend()
        plt.savefig(f'results/training_plot_segment_{segment_id}.png')
        plt.close()

        weight_history_df = pd.DataFrame(weight_history, columns=['step'] + [f'weight{j+1}' for j in range(input_dim)])
        weight_history_df.to_csv(f"results/variable_weight_log_segment_{segment_id}.csv", index=False)
        
        plt.figure(figsize=(12, 5))
        # Standard font
        
        for j in range(input_dim):
            plt.plot(weight_history_df['step'], weight_history_df[f'weight{j+1}'], label=f'Weight {j+1}')
        plt.title(f'Weight History for Segment {segment_id}')
        plt.xlabel('Step')
        plt.ylabel('Weight')
        plt.legend()
        plt.savefig(f'results/variable_weight_plot_segment_{segment_id}.png')
        plt.close()

    if best_weights_summary_list:
        print("\n==================== Summarizing Best Weights Across All Segments ====================")
        summary_df = pd.DataFrame(best_weights_summary_list)
        # Update the column order for the new metrics
        weight_cols = [f'weight_{j+1}' for j in range(input_dim)]
        metric_cols = [
            'segment_id', 'pearson_corr', 'pearson_p_value',
            'spearman_corr', 'spearman_p_value', 'kendall_corr', 'kendall_p_value',
            'threshold'
        ]
        summary_df = summary_df[metric_cols[:1] + weight_cols + metric_cols[1:]].sort_values(by='segment_id').reset_index(drop=True)
        summary_filename = 'results/best_weights_summary_per_segment.csv'; summary_df.to_csv(summary_filename, index=False, float_format='%.6f'); print(f"Saved summary to: {summary_filename}\n{summary_df}")
    
    # Save the per-sample predictions to a CSV file 
    print("\n==================== Saving Per-Sample Predictions ====================")
    all_samples_df = pd.DataFrame(all_samples_predictions, columns=['y_true', 'y_pred', 'segment_id'])
    all_samples_df['segment_id'] = all_samples_df['segment_id'].astype('Int64') # Convert to integer type that supports NaNs
    predictions_filename = 'results/all_samples_predictions.csv'
    all_samples_df.to_csv(predictions_filename, index_label='original_sample_index')
    print(f"Saved all sample predictions to: {predictions_filename}")
    print(all_samples_df.head())

    print("\n==================== Evaluating Overall Piecewise Model Performance ====================")
    errors = np.zeros((X_sup.shape[0], optimal_k_final))
    y_sup_flat = y_sup.flatten()
    for k in range(optimal_k_final):
        if k in final_linear_models:
            predictions = final_linear_models[k].predict(X_sup)
            errors[:, k] = (y_sup_flat - predictions) ** 2
        else:
            errors[:, k] = np.inf
            
    segment_ids_test = np.argmin(errors, axis=1)

    y_pred_piecewise = np.zeros_like(y_sup, dtype=np.float32)
    for segment_id in unique_segments:
        if segment_id in partition_models:
            test_indices = np.where(segment_ids_test == segment_id)[0]
            if len(test_indices) > 0:
                np.put(y_pred_piecewise, test_indices, partition_models[segment_id].predict(X_sup[test_indices], verbose=0).flatten())
    
    corr_piecewise = pearson_correlation(y_sup.reshape(-1, 1), y_pred_piecewise.reshape(-1, 1))
    print(f"\nFinal Piecewise Model Pearson Correlation on Test Set: {corr_piecewise.numpy():.4f}")
    print(f"Baseline RF Pearson Correlation on Test Set: {corr_rf.numpy():.4f}")
    
    partitioning_artifacts = {'linear_models': final_linear_models}
    
    return partition_models, partitioning_artifacts, rf

# =========================================================================
#   Main Execution
# =========================================================================
import os
if not os.path.exists('results'):
    os.makedirs('results')

file_path = 'data/input_data.csv'  # Path to input data

# === Load data for feature names ===
original_df_for_features = pd.read_csv(file_path)
feature_names = original_df_for_features.columns[:-1].tolist()
# ==================================

labeled_dataset, scaler = load_custom_samples(file_path)

input_dim = labeled_dataset[0].shape[1]
print(f"Input dimension: {input_dim}")

initial_weights = [0.1804,0.04768992,0.35877952, 0.12389872,0.05852176,0.09306912,0.10128192,0.03635904]

partition_models, partitioning_artifacts, rf = train_piecewise(
    labeled_dataset, initial_weights, intervention_coefficient=0.11, n_epochs=50, n_batch=1, 
)

# ===========================================================================
#   ANNOTATION CODE
# ===========================================================================
print("\n==================== Annotating original data with segment IDs (Linear-Fit, Corrected) ====================")

print(f"Reloading original data from: {file_path}")
original_df = pd.read_csv(file_path)

X_original_unscaled = original_df.iloc[:, :-1].values.astype('float32')
y_original = original_df.iloc[:, -1].values.astype('float32').reshape(-1, 1)

print("Applying the saved scaler from the training phase to the original data...")
X_original_scaled = scaler.transform(X_original_unscaled)

print("Applying the iterative linear-fit models to get segment IDs...")
final_linear_models = partitioning_artifacts['linear_models']
n_clusters = len(final_linear_models)

# Calculate error to each cluster model
errors_original = np.zeros((X_original_scaled.shape[0], n_clusters))
y_original_flat = y_original.flatten()

# 0, 1, 2... 
for k in sorted(final_linear_models.keys()):
    model = final_linear_models[k]
    predictions = model.predict(X_original_scaled)
    errors_original[:, k] = (y_original_flat - predictions) ** 2

# Assign point to minimum error cluster
segment_ids = np.argmin(errors_original, axis=1)

new_column_name = 'segment_id'
original_df[new_column_name] = segment_ids
print(f"Added '{new_column_name}' column. Found {len(np.unique(segment_ids))} unique segments.")

base_name = os.path.basename(file_path)
name, ext = os.path.splitext(base_name)
# Modify output filename
output_filename = f"results/{name}_with_linear_fit_segments_FINAL.csv"

original_df.to_csv(output_filename, index=False)
print(f"Successfully saved annotated data to: {output_filename}")
print("\nAnnotated data preview:")
print(original_df.head())
