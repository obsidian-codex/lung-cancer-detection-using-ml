import { useState, useRef } from 'react';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import { Badge } from '@/components/ui/badge';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Upload, Activity, Brain } from 'lucide-react';
import { useToast } from '@/hooks/use-toast';
import { cn } from '@/lib/utils';
import { api, CTAnalysisResult } from '@/services/api';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';

export function UploadPredict() {
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [isDragging, setIsDragging] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<CTAnalysisResult | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const { toast } = useToast();

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);

    if (e.dataTransfer.files?.length) {
      handleFileSelect(Array.from(e.dataTransfer.files));
    }
  };

  const handleFileSelect = (files: File[]) => {
    setSelectedFiles(files);
    setResult(null);
    toast({
      title: "Files Selected",
      description: `${files.length} DICOM files ready for analysis`,
    });
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files?.length) {
      handleFileSelect(Array.from(e.target.files));
    }
  };

  const handleAnalyze = async () => {
    if (selectedFiles.length === 0) return;

    setIsAnalyzing(true);
    setResult(null);

    try {
      const data = await api.analyzeCTScan(selectedFiles);
      setResult(data);
      toast({
        title: "Analysis Complete",
        description: `Found ${data.nodules.length} nodules in ${data.processingTime.toFixed(1)}s`,
      });
    } catch (error) {
      console.error(error);
      toast({
        title: "Analysis Failed",
        description: error instanceof Error ? error.message : "Connect Error. Check Backend Console.",
        variant: "destructive",
      });
    } finally {
      setIsAnalyzing(false);
    }
  };

  // Prepare graph data
  const chartData = result?.nodules.map((n, i) => ({
    name: `Nodule ${i + 1}`,
    score: n.malignancy_score, // 1-5 scale
    confidence: n.confidence
  }));

  const getRiskColor = (score: number) => {
    if (score < 2) return "bg-green-500";
    if (score < 3.5) return "bg-yellow-500";
    return "bg-red-500";
  };

  const getRiskLabel = (score: number) => {
    if (score < 2) return "Low Probability";
    if (score < 3.5) return "Indeterminate";
    return "Elevated Probability";
  };

  return (
    <div className="space-y-8 container mx-auto pb-10">
      <div>
        <h1 className="text-3xl font-headline font-bold text-foreground mb-2">
          Nodule Analysis (Research Prototype)
        </h1>
        <p className="text-muted-foreground">
          Upload DICOM series for 3D nodule detection and risk probability estimation.
          <span className="block text-xs mt-1">This tool provides research outputs only and is not a clinical diagnostic.</span>
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left Col: Upload */}
        <div className="lg:col-span-1 space-y-6">
          <Card className="bg-card text-card-foreground border-border">
            <CardHeader>
              <CardTitle>CT Scan Upload</CardTitle>
              <CardDescription>Select .dcm files (Minimum 30+ recommended for 3D)</CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <div
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
                className={cn(
                  "border-2 border-dashed rounded-lg p-8 text-center transition-colors duration-150 ease-in cursor-pointer",
                  isDragging
                    ? "border-primary bg-primary/5"
                    : "border-border hover:border-primary/50"
                )}
                onClick={() => fileInputRef.current?.click()}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  accept=".dcm,application/dicom" // Explicit accept
                  onChange={handleFileInputChange}
                  className="hidden"
                />

                <div className="space-y-4">
                  <Upload className="w-12 h-12 mx-auto text-muted-foreground" />
                  <div>
                    <p className="text-foreground font-medium">
                      {selectedFiles.length > 0
                        ? `${selectedFiles.length} files selected`
                        : "Drop DICOM folder here"}
                    </p>
                    <p className="text-xs text-muted-foreground mt-1">
                      Supports standard DICOM series
                    </p>
                  </div>
                </div>
              </div>

              <Button
                className="w-full"
                disabled={selectedFiles.length === 0 || isAnalyzing}
                onClick={handleAnalyze}
              >
                {isAnalyzing ? "Processing 3D Data..." : "Run AI Analysis"}
              </Button>
            </CardContent>
          </Card>
        </div>

        {/* Right Col: Results */}
        <div className="lg:col-span-2 space-y-6">
          {result && (
            <Tabs defaultValue="nodules" className="w-full">
              <TabsList className="grid w-full grid-cols-2">
                <TabsTrigger value="nodules">Detailed Findings</TabsTrigger>
                <TabsTrigger value="summary">Risk Overview</TabsTrigger>
              </TabsList>

              <TabsContent value="nodules" className="space-y-4 mt-4">
                {result.nodules.length === 0 ? (
                  <Card>
                    <CardContent className="p-6 text-center text-muted-foreground">
                      No nodules detected.
                    </CardContent>
                  </Card>
                ) : (
                  result.nodules.map((nodule, idx) => (
                    <Card key={idx} className="overflow-hidden">
                      <div className="flex flex-col md:flex-row">
                        {/* Images */}
                        <div className="w-full md:w-1/3 bg-black flex flex-col">
                          <div className="relative aspect-square">
                            <img
                              src={`http://localhost:5000${nodule.orig_image}`}
                              className="w-full h-full object-cover"
                              alt="Original"
                            />
                            <Badge className="absolute top-2 left-2 bg-black/50">CT Slice</Badge>
                          </div>
                          <div className="relative aspect-square">
                            <img
                              src={`http://localhost:5000${nodule.cam_image}`}
                              className="w-full h-full object-cover"
                              alt="Grad-CAM"
                            />
                            <Badge className="absolute top-2 left-2 bg-black/50">AI Attention (Grad-CAM)</Badge>
                          </div>
                        </div>

                        {/* Info */}
                        <div className="p-6 flex-1 space-y-4">
                          <div className="flex justify-between items-start">
                            <div>
                              <h3 className="text-xl font-bold">Nodule #{idx + 1}</h3>
                              <p className="text-sm text-muted-foreground">
                                Loc: ({nodule.location.x}, {nodule.location.y}, {nodule.location.z})
                              </p>
                            </div>
                            <Badge className={getRiskColor(nodule.malignancy_score)}>
                              {getRiskLabel(nodule.malignancy_score)}
                            </Badge>
                          </div>

                          <div className="grid grid-cols-2 gap-4">
                            <div className="space-y-2">
                              <p className="text-sm font-medium">Risk Probability</p>
                              <div className="flex items-center gap-2">
                                <Activity className="w-4 h-4 text-primary" />
                                <span className="text-2xl font-bold">{nodule.malignancy_score.toFixed(1)}</span>
                                <span className="text-muted-foreground">/ 5.0</span>
                              </div>
                              <Progress value={(nodule.malignancy_score / 5) * 100} className="h-2" />
                            </div>

                            <div className="space-y-2">
                              <p className="text-sm font-medium">Detection Certainty</p>
                              <div className="flex items-center gap-2">
                                <Brain className="w-4 h-4 text-blue-500" />
                                <span className="text-2xl font-bold">{(nodule.confidence * 100).toFixed(0)}%</span>
                              </div>
                              <p className="text-xs text-muted-foreground">Based on 3D volumetric analysis</p>
                            </div>
                          </div>

                          <div className="pt-4 border-t border-border">
                            <h4 className="text-sm font-semibold mb-2">Model Notes</h4>
                            <p className="text-sm text-muted-foreground">
                              Region of interest detected at slice {nodule.location.z} (2D view shown; prediction uses full 3D context).
                              Attention map below highlights areas influencing the model's output.
                            </p>
                          </div>
                        </div>
                      </div>
                    </Card>
                  ))
                )}
              </TabsContent>

              <TabsContent value="summary" className="mt-4">
                <Card>
                  <CardHeader>
                    <CardTitle>Risk Probability Distribution</CardTitle>
                    <p className="text-xs text-muted-foreground">Lower scores indicate benign characteristics; higher scores indicate features associated with malignancy in training data.</p>
                  </CardHeader>
                  <CardContent className="h-[400px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={chartData}>
                        <XAxis dataKey="name" />
                        <YAxis domain={[0, 5]} label={{ value: 'Malignancy Score (1-5)', angle: -90, position: 'insideLeft' }} />
                        <Tooltip
                          contentStyle={{ backgroundColor: '#1f2937', color: '#fff' }}
                          cursor={{ fill: 'transparent' }}
                        />
                        <Bar dataKey="score" name="Malignancy Score" radius={[4, 4, 0, 0]}>
                          {chartData?.map((entry, index) => (
                            <Cell key={`cell-${index}`} fill={entry.score > 3.5 ? '#ef4444' : entry.score > 2 ? '#eab308' : '#22c55e'} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </CardContent>
                </Card>
              </TabsContent>
            </Tabs>
          )}
        </div>
      </div>
    </div>
  );
}
