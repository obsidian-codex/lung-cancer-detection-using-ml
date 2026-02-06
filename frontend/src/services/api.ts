/**
 * API Service Layer
 * -----------------
 * Centralized API calls for ML backend communication.
 */

export const API_BASE = 'http://127.0.0.1:5000/api';

// Helper for handling fetch errors
async function handleResponse<T>(response: Response): Promise<T> {
    if (!response.ok) {
        const error = await response.text();
        throw new Error(`API Error: ${response.status} - ${error}`);
    }
    return response.json();
}

// Types
export interface SystemStatus {
    status: 'active' | 'inactive';
    model_loaded: boolean;
    yolo_loaded: boolean;
    metrics: {
        model_accuracy: number;
        validation_accuracy: number;
        training_images: number;
    };
    last_updated: string;
}

export interface NoduleResult {
    id: number;
    z_index: number;
    location: { x: number; y: number; z: number };
    malignancy_score: number;
    confidence: number;
    cam_image: string;
    orig_image: string;
}

export interface CTAnalysisResult {
    patientId: string;
    scanDate: string;
    totalSlices: number;
    nodules: NoduleResult[];
    processingTime: number;
}

export interface TrainingEpoch {
    epoch: number;
    accuracy: number;
    loss: number;
    val_accuracy?: number;
    val_loss?: number;
}

export interface TrainingHistory {
    epochs: TrainingEpoch[];
}

export interface DatasetStats {
    total_scans: number;
    total_nodules: number;
    consensus_nodules: number;
    malignancy_distribution: Record<string, number>;
    data_distribution?: { category: string; count: number }[];
}

export interface ModelInfo {
    yolo: {
        version: string;
        purpose: string;
        input_size: string;
        trained: boolean;
    };
    cnn: {
        architecture: string;
        purpose: string;
        input_size: string;
        parameters: string;
        trained: boolean;
    };
    explainability: {
        method: string;
        target_layer: string;
    };
}

// API Functions
export const api = {
    /**
     * Get system status and current metrics
     */
    getStatus: async (): Promise<SystemStatus> => {
        const response = await fetch(`${API_BASE}/status`);
        return handleResponse<SystemStatus>(response);
    },

    /**
     * Upload and analyze CT scan (DICOM files)
     */
    analyzeCTScan: async (files: FileList | File[]): Promise<CTAnalysisResult> => {
        const formData = new FormData();
        Array.from(files).forEach((file) => {
            formData.append('files', file);
        });

        const response = await fetch(`${API_BASE}/analyze-ct`, {
            method: 'POST',
            body: formData,
        });
        return handleResponse<CTAnalysisResult>(response);
    },

    /**
     * Get training metrics history
     */
    getTrainingHistory: async (): Promise<TrainingHistory> => {
        const response = await fetch(`${API_BASE}/training/history`);
        return handleResponse<TrainingHistory>(response);
    },

    /**
     * Get dataset statistics
     */
    getDatasetStats: async (): Promise<DatasetStats> => {
        const response = await fetch(`${API_BASE}/dataset/stats`);
        return handleResponse<DatasetStats>(response);
    },

    /**
     * Get current model information
     */
    getModelInfo: async (): Promise<ModelInfo> => {
        const response = await fetch(`${API_BASE}/model/info`);
        return handleResponse<ModelInfo>(response);
    },

    /**
     * Trigger model retraining
     */
    triggerRetrain: async (): Promise<{ status: string; message: string; job_id: string }> => {
        const response = await fetch(`${API_BASE}/model/retrain`, {
            method: 'POST',
        });
        return handleResponse(response);
    },

    /**
     * Health check
     */
    healthCheck: async (): Promise<{ status: string }> => {
        const response = await fetch('http://localhost:5000/health');
        return handleResponse(response);
    },
};

export default api;
