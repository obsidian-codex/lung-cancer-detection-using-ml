import { useState, useEffect } from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import { Upload, TrendingUp, Database, CheckCircle2, Activity, AlertCircle } from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { api, SystemStatus, TrainingHistory } from '@/services/api';

export function Dashboard() {
  const navigate = useNavigate();
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [trainingHistory, setTrainingHistory] = useState<TrainingHistory | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchData = async () => {
      try {
        setLoading(true);
        const [statusData, historyData] = await Promise.all([
          api.getStatus(),
          api.getTrainingHistory(),
        ]);
        setStatus(statusData);
        setTrainingHistory(historyData);
        setError(null);
      } catch (err) {
        setError('Could not connect to ML backend. Make sure the server is running.');
        console.error(err);
      } finally {
        setLoading(false);
      }
    };

    fetchData();
    // Refresh every 30 seconds
    const interval = setInterval(fetchData, 30000);
    return () => clearInterval(interval);
  }, []);

  // Get latest metrics
  const modelAccuracy = status?.metrics?.model_accuracy ?? 0;
  const valAccuracy = status?.metrics?.validation_accuracy ?? 0;
  const trainingImages = status?.metrics?.training_images ?? 0;
  const accuracyData = trainingHistory?.epochs ?? [];

  return (
    <div className="space-y-8">
      {/* Hero Banner */}
      <div
        className="relative h-56 rounded-2xl overflow-hidden flex items-center justify-center shadow-2xl"
        style={{
          background: 'linear-gradient(135deg, hsl(221, 83%, 53%) 0%, hsl(262, 83%, 58%) 50%, hsl(168, 76%, 42%) 100%)',
        }}
      >
        {/* Removed Anima background image */}
        <div className="absolute inset-0 bg-gradient-to-t from-black/30 to-transparent" />
        <div className="text-center z-10 px-4">
          <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-white/10 backdrop-blur-md border border-white/20 mb-4">
            <span className={`w-2 h-2 rounded-full ${status?.status === 'active' ? 'bg-success animate-pulse' : 'bg-warning'}`} />
            <span className="text-sm font-medium text-white">
              {status?.status === 'active' ? 'AI Pipeline Active' : 'Connecting...'}
            </span>
          </div>
          <h1 className="text-5xl font-headline font-black text-white mb-3 tracking-tight">
            Lung Nodule Detection AI
          </h1>
          <p className="text-lg text-white/95 font-medium max-w-2xl mx-auto">
            2-Stage Pipeline: Sliding Window Detection + 3D CNN Malignancy Assessment
          </p>
        </div>
      </div>

      {/* Error Banner */}
      {error && (
        <div className="flex items-center gap-3 p-4 bg-destructive/10 border border-destructive/20 rounded-lg">
          <AlertCircle className="w-5 h-5 text-destructive" />
          <p className="text-sm text-destructive">{error}</p>
          <Button
            variant="outline"
            size="sm"
            className="ml-auto"
            onClick={() => window.location.reload()}
          >
            Retry
          </Button>
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        <Card className="bg-gradient-to-br from-card to-muted/30 text-card-foreground border-border/50 shadow-lg hover:shadow-xl transition-all duration-300 hover:-translate-y-1">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-semibold text-foreground">Dice Score</CardTitle>
            <div className="w-10 h-10 rounded-xl bg-success/10 flex items-center justify-center">
              <TrendingUp className="w-5 h-5 text-success" strokeWidth={2} />
            </div>
          </CardHeader>
          <CardContent>
            <div className="text-4xl font-black text-foreground mb-3 tracking-tight">
              {loading ? '...' : `${modelAccuracy.toFixed(1)}%`}
            </div>
            <Progress value={modelAccuracy} className="h-2.5" />
            <p className="text-xs text-muted-foreground mt-3 font-medium">
              3D CNN Segmentation Quality
            </p>
          </CardContent>
        </Card>

        <Card className="bg-gradient-to-br from-card to-muted/30 text-card-foreground border-border/50 shadow-lg hover:shadow-xl transition-all duration-300 hover:-translate-y-1">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-semibold text-foreground">Training Data</CardTitle>
            <div className="w-10 h-10 rounded-xl bg-tertiary/10 flex items-center justify-center">
              <Database className="w-5 h-5 text-tertiary" strokeWidth={2} />
            </div>
          </CardHeader>
          <CardContent>
            <div className="text-4xl font-black text-foreground mb-3 tracking-tight">
              {loading ? '...' : trainingImages.toLocaleString()}
            </div>
            <Progress value={85} className="h-2.5" />
            <p className="text-xs text-muted-foreground mt-3 font-medium">
              Nodule annotations
            </p>
          </CardContent>
        </Card>

        <Card className="bg-gradient-to-br from-card to-muted/30 text-card-foreground border-border/50 shadow-lg hover:shadow-xl transition-all duration-300 hover:-translate-y-1">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm font-semibold text-foreground">Sensitivity</CardTitle>
            <div className="w-10 h-10 rounded-xl bg-success/10 flex items-center justify-center">
              <CheckCircle2 className="w-5 h-5 text-success" strokeWidth={2} />
            </div>
          </CardHeader>
          <CardContent>
            <div className="text-4xl font-black text-foreground mb-3 tracking-tight">
              {loading ? '...' : `${valAccuracy.toFixed(1)}%`}
            </div>
            <Progress value={valAccuracy} className="h-2.5" />
            <p className="text-xs text-muted-foreground mt-3 font-medium">
              Recall Rate (Stage 1)
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Chart and CTA */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <Card className="lg:col-span-2 bg-gradient-to-br from-card to-muted/30 text-card-foreground border-border/50 shadow-lg">
          <CardHeader>
            <CardTitle className="text-foreground font-bold text-lg">Training Progress</CardTitle>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={accuracyData}>
                <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                <XAxis
                  dataKey="epoch"
                  stroke="hsl(var(--muted-foreground))"
                  label={{ value: 'Epoch', position: 'insideBottom', offset: -5, fill: 'hsl(var(--foreground))' }}
                />
                <YAxis
                  stroke="hsl(var(--muted-foreground))"
                  label={{ value: 'Accuracy (%)', angle: -90, position: 'insideLeft', fill: 'hsl(var(--foreground))' }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'hsl(var(--popover))',
                    border: '1px solid hsl(var(--border))',
                    color: 'hsl(var(--popover-foreground))'
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="accuracy"
                  stroke="hsl(var(--primary))"
                  strokeWidth={2}
                  dot={{ fill: 'hsl(var(--primary))' }}
                  name="Training"
                />
                <Line
                  type="monotone"
                  dataKey="val_accuracy"
                  stroke="hsl(var(--tertiary))"
                  strokeWidth={2}
                  dot={{ fill: 'hsl(var(--tertiary))' }}
                  name="Validation"
                />
              </LineChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>

        <Card className="bg-gradient-to-br from-card to-muted/30 text-card-foreground border-border/50 shadow-lg flex flex-col justify-center">
          <CardHeader>
            <CardTitle className="text-foreground font-bold text-lg">Quick Actions</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <Button
              className="w-full gradient-primary text-primary-foreground hover:opacity-90 shadow-lg hover:shadow-xl transition-all duration-300 hover:scale-105 font-semibold h-12"
              onClick={() => navigate('/upload')}
            >
              <Upload className="w-5 h-5 mr-2" strokeWidth={2} />
              Analyze CT Scan
            </Button>
            <Button
              variant="outline"
              className="w-full bg-card/50 text-foreground border-border hover:bg-muted hover:border-primary/50 transition-all duration-300 hover:scale-105 font-semibold h-12"
              onClick={() => navigate('/analytics')}
            >
              <TrendingUp className="w-5 h-5 mr-2" strokeWidth={2} />
              View Analytics
            </Button>
            <Button
              variant="outline"
              className="w-full bg-card/50 text-foreground border-border hover:bg-muted hover:border-primary/50 transition-all duration-300 hover:scale-105 font-semibold h-12"
              onClick={() => navigate('/model-management')}
            >
              <Activity className="w-5 h-5 mr-2" strokeWidth={2} />
              Model Status
            </Button>
          </CardContent>
        </Card>
      </div>

      {/* Pipeline Overview */}
      <Card className="bg-card text-card-foreground border-border">
        <CardHeader>
          <CardTitle className="text-foreground">Detection Pipeline</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="p-4 bg-primary/5 border border-primary/20 rounded-lg">
              <div className="text-sm font-medium text-primary mb-1">Stage 1</div>
              <div className="text-lg font-bold text-foreground">Sliding Window</div>
              <p className="text-sm text-muted-foreground mt-2">
                Scanning 3D volume with high-sensitivity windows (Stride 10)
              </p>
            </div>
            <div className="p-4 bg-tertiary/5 border border-tertiary/20 rounded-lg">
              <div className="text-sm font-medium text-tertiary mb-1">Stage 2</div>
              <div className="text-lg font-bold text-foreground">3D CNN Analysis</div>
              <p className="text-sm text-muted-foreground mt-2">
                Volumetric malignancy probability assessment
              </p>
            </div>
            <div className="p-4 bg-warning/5 border border-warning/20 rounded-lg">
              <div className="text-sm font-medium text-warning mb-1">Explainability</div>
              <div className="text-lg font-bold text-foreground">Grad-CAM</div>
              <p className="text-sm text-muted-foreground mt-2">
                3D saliency maps highlighting model attention
              </p>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

