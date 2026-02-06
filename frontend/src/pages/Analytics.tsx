import { useState, useEffect } from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { api, TrainingHistory, DatasetStats } from '@/services/api';

export function Analytics() {
  const [timeRange, setTimeRange] = useState('all');
  const [trainingData, setTrainingData] = useState<TrainingHistory['epochs']>([]);
  const [datasetStats, setDatasetStats] = useState<DatasetStats | null>(null);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [historyData, statsData] = await Promise.all([
          api.getTrainingHistory(),
          api.getDatasetStats(),
        ]);
        setTrainingData(historyData.epochs);
        setDatasetStats(statsData);
      } catch (error) {
        console.error('Failed to fetch analytics data:', error);
      }
    };
    fetchData();
  }, []);

  // Build data distribution from stats
  const dataDistribution = datasetStats?.data_distribution ?? [
    { category: 'Benign (1-2)', count: 0 },
    { category: 'Indeterminate (3)', count: 0 },
    { category: 'Malignant (4-5)', count: 0 },
  ];

  return (
    <div className="space-y-8">
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <h1 className="text-3xl font-headline font-bold text-foreground mb-2">
            Analytics
          </h1>
          <p className="text-muted-foreground">
            Model performance metrics and training insights
          </p>
        </div>

        <Select value={timeRange} onValueChange={setTimeRange}>
          <SelectTrigger className="w-48 bg-background text-foreground border-border">
            <SelectValue placeholder="Select time range" />
          </SelectTrigger>
          <SelectContent className="bg-popover text-popover-foreground">
            <SelectItem value="all">All Time</SelectItem>
            <SelectItem value="30d">Last 30 Days</SelectItem>
            <SelectItem value="7d">Last 7 Days</SelectItem>
            <SelectItem value="24h">Last 24 Hours</SelectItem>
          </SelectContent>
        </Select>
      </div>

      <Tabs defaultValue="training" className="space-y-6">
        <TabsList className="bg-muted text-muted-foreground">
          <TabsTrigger value="training" className="data-[state=active]:bg-background data-[state=active]:text-foreground">
            Training Metrics
          </TabsTrigger>
          <TabsTrigger value="validation" className="data-[state=active]:bg-background data-[state=active]:text-foreground">
            Validation Metrics
          </TabsTrigger>
          <TabsTrigger value="distribution" className="data-[state=active]:bg-background data-[state=active]:text-foreground">
            Data Distribution
          </TabsTrigger>
        </TabsList>

        <TabsContent value="training" className="space-y-6">
          <Card className="bg-card text-card-foreground border-border">
            <CardHeader>
              <CardTitle className="text-foreground">Training Accuracy</CardTitle>
            </CardHeader>
            <CardContent>
              <ResponsiveContainer width="100%" height={350}>
                <LineChart data={trainingData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                  <XAxis
                    dataKey="epoch"
                    stroke="hsl(var(--muted-foreground))"
                    label={{ value: 'Epoch', position: 'insideBottom', offset: -5, fill: 'hsl(var(--foreground))' }}
                  />
                  <YAxis
                    stroke="hsl(var(--muted-foreground))"
                    label={{ value: 'Dice Score (%)', angle: -90, position: 'insideLeft', fill: 'hsl(var(--foreground))' }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: 'hsl(var(--popover))',
                      border: '1px solid hsl(var(--border))',
                      color: 'hsl(var(--popover-foreground))'
                    }}
                  />
                  <Legend wrapperStyle={{ color: 'hsl(var(--foreground))' }} />
                  <Line
                    type="monotone"
                    dataKey="accuracy"
                    stroke="hsl(var(--primary))"
                    strokeWidth={2}
                    name="Dice Score"
                  />
                </LineChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>

          <Card className="bg-card text-card-foreground border-border">
            <CardHeader>
              <CardTitle className="text-foreground">Training Loss</CardTitle>
            </CardHeader>
            <CardContent>
              <ResponsiveContainer width="100%" height={350}>
                <LineChart data={trainingData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                  <XAxis
                    dataKey="epoch"
                    stroke="hsl(var(--muted-foreground))"
                    label={{ value: 'Epoch', position: 'insideBottom', offset: -5, fill: 'hsl(var(--foreground))' }}
                  />
                  <YAxis
                    stroke="hsl(var(--muted-foreground))"
                    label={{ value: 'Loss', angle: -90, position: 'insideLeft', fill: 'hsl(var(--foreground))' }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: 'hsl(var(--popover))',
                      border: '1px solid hsl(var(--border))',
                      color: 'hsl(var(--popover-foreground))'
                    }}
                  />
                  <Legend wrapperStyle={{ color: 'hsl(var(--foreground))' }} />
                  <Line
                    type="monotone"
                    dataKey="loss"
                    stroke="hsl(var(--destructive))"
                    strokeWidth={2}
                    name="Loss"
                  />
                </LineChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="validation" className="space-y-6">
          <Card className="bg-card text-card-foreground border-border">
            <CardHeader>
              <CardTitle className="text-foreground">Validation Accuracy</CardTitle>
            </CardHeader>
            <CardContent>
              <ResponsiveContainer width="100%" height={350}>
                <LineChart data={trainingData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                  <XAxis
                    dataKey="epoch"
                    stroke="hsl(var(--muted-foreground))"
                    label={{ value: 'Epoch', position: 'insideBottom', offset: -5, fill: 'hsl(var(--foreground))' }}
                  />
                  <YAxis
                    stroke="hsl(var(--muted-foreground))"
                    label={{ value: 'Dice Score (%)', angle: -90, position: 'insideLeft', fill: 'hsl(var(--foreground))' }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: 'hsl(var(--popover))',
                      border: '1px solid hsl(var(--border))',
                      color: 'hsl(var(--popover-foreground))'
                    }}
                  />
                  <Legend wrapperStyle={{ color: 'hsl(var(--foreground))' }} />
                  <Line
                    type="monotone"
                    dataKey="val_accuracy"
                    stroke="hsl(var(--tertiary))"
                    strokeWidth={2}
                    name="Val Dice Score"
                  />
                </LineChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>

          <Card className="bg-card text-card-foreground border-border">
            <CardHeader>
              <CardTitle className="text-foreground">Validation Loss</CardTitle>
            </CardHeader>
            <CardContent>
              <ResponsiveContainer width="100%" height={350}>
                <LineChart data={trainingData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                  <XAxis
                    dataKey="epoch"
                    stroke="hsl(var(--muted-foreground))"
                    label={{ value: 'Epoch', position: 'insideBottom', offset: -5, fill: 'hsl(var(--foreground))' }}
                  />
                  <YAxis
                    stroke="hsl(var(--muted-foreground))"
                    label={{ value: 'Loss', angle: -90, position: 'insideLeft', fill: 'hsl(var(--foreground))' }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: 'hsl(var(--popover))',
                      border: '1px solid hsl(var(--border))',
                      color: 'hsl(var(--popover-foreground))'
                    }}
                  />
                  <Legend wrapperStyle={{ color: 'hsl(var(--foreground))' }} />
                  <Line
                    type="monotone"
                    dataKey="val_loss"
                    stroke="hsl(var(--warning))"
                    strokeWidth={2}
                    name="Loss"
                  />
                </LineChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="distribution" className="space-y-6">
          <Card className="bg-card text-card-foreground border-border">
            <CardHeader>
              <CardTitle className="text-foreground">Dataset Distribution</CardTitle>
            </CardHeader>
            <CardContent>
              <ResponsiveContainer width="100%" height={400}>
                <BarChart data={dataDistribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                  <XAxis
                    dataKey="category"
                    stroke="hsl(var(--muted-foreground))"
                  />
                  <YAxis
                    stroke="hsl(var(--muted-foreground))"
                    label={{ value: 'Number of Images', angle: -90, position: 'insideLeft', fill: 'hsl(var(--foreground))' }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: 'hsl(var(--popover))',
                      border: '1px solid hsl(var(--border))',
                      color: 'hsl(var(--popover-foreground))'
                    }}
                  />
                  <Bar dataKey="count" fill="hsl(var(--primary))" />
                </BarChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {dataDistribution.map((item) => (
              <Card key={item.category} className="bg-card text-card-foreground border-border">
                <CardHeader>
                  <CardTitle className="text-sm font-medium text-foreground">{item.category}</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="text-3xl font-bold text-foreground">
                    {item.count.toLocaleString()}
                  </div>
                  <p className="text-xs text-muted-foreground mt-2">
                    {((item.count / 12847) * 100).toFixed(1)}% of total dataset
                  </p>
                </CardContent>
              </Card>
            ))}
          </div>
        </TabsContent>
      </Tabs>
    </div>
  );
}
