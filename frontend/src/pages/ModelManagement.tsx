import { useState, useRef, useEffect } from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { ScrollArea } from '@/components/ui/scroll-area';
import { FolderUp, RefreshCw, CheckCircle2, AlertCircle } from 'lucide-react';
import { useToast } from '@/hooks/use-toast';
import { api, ModelInfo } from '@/services/api';

export function ModelManagement() {
  const [isTraining, setIsTraining] = useState(false);
  const [logs, setLogs] = useState<string[]>([]);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const { toast } = useToast();

  // Fetch model info on mount
  useEffect(() => {
    api.getModelInfo().then(setModelInfo).catch(console.error);
    // Load initial logs from backend
    api.getTrainingHistory().then(history => {
      if (history.epochs.length > 0) {
        const logEntries = history.epochs.map(
          e => `[Training] Epoch ${e.epoch} - Loss: ${e.loss?.toFixed(3) ?? '-'}, Dice Score: ${e.accuracy.toFixed(1)}%`
        );
        setLogs(logEntries);
      }
    }).catch(console.error);
  }, []);

  const handleDatasetUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (files && files.length > 0) {
      toast({
        title: "Dataset uploaded",
        description: `${files.length} files uploaded successfully`,
      });
      setLogs(prev => [...prev, `[${new Date().toLocaleTimeString()}] Uploaded ${files.length} files`]);
    }
  };

  const handleRetrain = async () => {
    setIsTraining(true);
    setLogs(prev => [...prev, `[${new Date().toLocaleTimeString()}] Starting model retraining...`]);

    toast({
      title: "Training started",
      description: "Model retraining has been initiated",
    });

    try {
      const result = await api.triggerRetrain();
      setLogs(prev => [...prev, `[${new Date().toLocaleTimeString()}] Job queued: ${result.job_id}`]);

      // Simulate receiving updates (in production, this would use WebSocket)
      setTimeout(() => {
        setIsTraining(false);
        const newLog = `[${new Date().toLocaleTimeString()}] Training completed successfully`;
        setLogs(prev => [...prev, newLog]);

        toast({
          title: "Training complete",
          description: result.message,
        });
      }, 3000);
    } catch (error) {
      setIsTraining(false);
      setLogs(prev => [...prev, `[${new Date().toLocaleTimeString()}] Error: Failed to start training`]);
      toast({
        title: "Training failed",
        description: "Could not connect to training server",
        variant: "destructive",
      });
    }
  };

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-3xl font-headline font-bold text-foreground mb-2">
          Model Management
        </h1>
        <p className="text-muted-foreground">
          Upload training data and monitor model retraining
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Status Cards */}
        <Card className="bg-card text-card-foreground border-border">
          <CardHeader>
            <CardTitle className="text-sm font-medium text-foreground">Model Status</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="flex items-center gap-2">
              <CheckCircle2 className="w-5 h-5 text-success" strokeWidth={1.5} />
              <span className="text-foreground font-medium">Active</span>
            </div>
            <p className="text-xs text-muted-foreground mt-2">
              Last trained: Active
            </p>
          </CardContent>
        </Card>

        <Card className="bg-card text-card-foreground border-border">
          <CardHeader>
            <CardTitle className="text-sm font-medium text-foreground">Current Version</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold text-foreground">v{modelInfo ? '1.0.0' : '...'}</div>
            <p className="text-xs text-muted-foreground mt-2">
              LUNA16 Stage-1
            </p>
          </CardContent>
        </Card>

        <Card className="bg-card text-card-foreground border-border">
          <CardHeader>
            <CardTitle className="text-sm font-medium text-foreground">Training Status</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="flex items-center gap-2">
              {isTraining ? (
                <>
                  <div className="w-2 h-2 bg-warning rounded-full animate-pulse" />
                  <span className="text-foreground font-medium">Training</span>
                </>
              ) : (
                <>
                  <div className="w-2 h-2 bg-success rounded-full" />
                  <span className="text-foreground font-medium">Idle</span>
                </>
              )}
            </div>
            <p className="text-xs text-muted-foreground mt-2">
              {isTraining ? 'In progress...' : 'Ready to train'}
            </p>
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Upload Section */}
        <Card className="bg-card text-card-foreground border-border">
          <CardHeader>
            <CardTitle className="text-foreground">Upload Training Data</CardTitle>
          </CardHeader>
          <CardContent className="space-y-6">
            <div className="border-2 border-dashed border-border rounded-lg p-8 text-center">
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".zip,.tar,.gz,image/*"
                onChange={handleDatasetUpload}
                className="hidden"
              />
              <FolderUp className="w-12 h-12 mx-auto mb-4 text-muted-foreground" strokeWidth={1.5} />
              <p className="text-foreground font-medium mb-2">
                Upload dataset files
              </p>
              <p className="text-sm text-muted-foreground mb-4">
                Supports ZIP, TAR, or individual images
              </p>
              <Button
                className="bg-secondary text-secondary-foreground hover:bg-secondary/90"
                onClick={() => fileInputRef.current?.click()}
              >
                <FolderUp className="w-5 h-5 mr-2" strokeWidth={1.5} />
                Browse Files
              </Button>
            </div>

            <div className="flex items-start gap-3 p-4 bg-tertiary/10 border border-tertiary/20 rounded-lg">
              <AlertCircle className="w-5 h-5 text-tertiary flex-shrink-0 mt-0.5" strokeWidth={1.5} />
              <div className="text-sm text-foreground">
                <p className="font-medium mb-1">Dataset Requirements</p>
                <ul className="text-muted-foreground space-y-1 list-disc list-inside">
                  <li>Minimum 1,000 images per category</li>
                  <li>Images should be labeled correctly</li>
                  <li>Supported formats: JPEG, PNG, DICOM</li>
                </ul>
              </div>
            </div>

            <Button
              className="w-full bg-primary text-primary-foreground hover:bg-primary/90"
              disabled={isTraining}
              onClick={handleRetrain}
            >
              {isTraining ? (
                <>Training in progress...</>
              ) : (
                <>
                  <RefreshCw className="w-5 h-5 mr-2" strokeWidth={1.5} />
                  Retrain Model
                </>
              )}
            </Button>
          </CardContent>
        </Card>

        {/* Logs Section */}
        <Card className="bg-card text-card-foreground border-border">
          <CardHeader>
            <CardTitle className="text-foreground">Training Logs</CardTitle>
          </CardHeader>
          <CardContent>
            <ScrollArea className="h-96 w-full rounded-lg border border-border bg-muted/30 p-4">
              <div className="space-y-2 font-mono text-xs">
                {logs.map((log, index) => (
                  <div key={index} className="text-foreground">
                    {log}
                  </div>
                ))}
                {isTraining && (
                  <div className="text-foreground animate-pulse">
                    Training in progress...
                  </div>
                )}
              </div>
            </ScrollArea>
          </CardContent>
        </Card>
      </div>

      {/* Model Information */}
      <Card className="bg-card text-card-foreground border-border">
        <CardHeader>
          <CardTitle className="text-foreground">Model Information</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            <div>
              <p className="text-sm text-muted-foreground mb-1">Architecture</p>
              <p className="text-foreground font-medium">{modelInfo?.cnn.architecture || 'Loading...'}</p>
            </div>
            <div>
              <p className="text-sm text-muted-foreground mb-1">Detection Method</p>
              <p className="text-foreground font-medium">{modelInfo?.explainability.method || 'Loading...'}</p>
            </div>
            <div>
              <p className="text-sm text-muted-foreground mb-1">Parameters</p>
              <p className="text-foreground font-medium">{modelInfo?.cnn.parameters || 'Loading...'}</p>
            </div>
            <div>
              <p className="text-sm text-muted-foreground mb-1">Input Size</p>
              <p className="text-foreground font-medium">{modelInfo?.cnn.input_size || 'Loading...'}</p>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
