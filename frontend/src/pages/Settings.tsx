import { useState, useEffect } from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Switch } from '@/components/ui/switch';
import { Separator } from '@/components/ui/separator';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { useToast } from '@/hooks/use-toast';
import { Save, Eye, EyeOff, Settings as SettingsIcon, Database } from 'lucide-react';
import { ModelManagement } from './ModelManagement';
import { api } from '@/services/api';

export function Settings() {
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');

  const [status, setStatus] = useState<any>(null);

  const [showApiKey, setShowApiKey] = useState(false);
  const [settings, setSettings] = useState({
    apiKey: '••••••••••••••••••••',
    storagePath: '/var/lungdetect/models',
    autoRetrain: true,
    emailNotifications: true,
    confidenceThreshold: 85,
  });
  const { toast } = useToast();

  // Poll for real status
  useEffect(() => {
    const fetchStatus = async () => {
      try {
        const s = await api.getStatus();
        setStatus(s);
      } catch (e) { console.error(e); }
    };
    fetchStatus();
    const interval = setInterval(fetchStatus, 5000); // 5s polling
    return () => clearInterval(interval);
  }, []);

  const handleLogin = (e: React.FormEvent) => {
    e.preventDefault();
    if (password === '101105') {
      setIsAuthenticated(true);
      setError('');
    } else {
      setError('Invalid password');
    }
  };

  const handleSave = () => {
    toast({
      title: "Settings saved",
      description: "Your preferences have been updated successfully",
    });
  };

  // Dynamic Status Text
  const trainingStatusText = status?.metrics?.training_images > 0
    ? `Running (Epoch ${status?.metrics?.current_epoch || '?'}/100)`
    : 'Idle';

  const activeModelText = status?.yolo_loaded ? 'YOLOv8s-Local (Active)' : 'Not Loaded';

  if (!isAuthenticated) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] space-y-6">
        <div className="text-center space-y-2">
          <h1 className="text-3xl font-headline font-bold text-foreground">
            Developer Options
          </h1>
          <p className="text-muted-foreground">
            Enter authorized access code to continue
          </p>
        </div>

        <Card className="w-full max-w-md bg-card border-border">
          <CardHeader>
            <CardTitle>Access Required</CardTitle>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleLogin} className="space-y-4">
              <div className="space-y-2">
                <Label htmlFor="password">Access Code</Label>
                <Input
                  id="password"
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter code..."
                  className="bg-background"
                />
                {error && <p className="text-sm text-destructive font-medium">{error}</p>}
              </div>
              <Button type="submit" className="w-full">
                Verify Access
              </Button>
            </form>
          </CardContent>
        </Card>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-headline font-bold text-foreground mb-2">
          Developer Configuration
        </h1>
        <p className="text-muted-foreground">
          Advanced settings, API keys, and model retraining parameters
        </p>
      </div>

      <Tabs defaultValue="config" className="space-y-6">
        <TabsList className="grid w-full grid-cols-2 max-w-[400px]">
          <TabsTrigger value="config" className="flex items-center gap-2">
            <SettingsIcon className="w-4 h-4" />
            Configuration
          </TabsTrigger>
          <TabsTrigger value="models" className="flex items-center gap-2">
            <Database className="w-4 h-4" />
            Model Management
          </TabsTrigger>
        </TabsList>

        <TabsContent value="config" className="space-y-6">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* API Configuration */}
            <Card className="bg-card text-card-foreground border-border">
              <CardHeader>
                <CardTitle className="text-foreground">API Configuration</CardTitle>
              </CardHeader>
              <CardContent className="space-y-6">
                <div className="space-y-2">
                  <Label htmlFor="apiKey" className="text-foreground">API Key</Label>
                  <div className="relative">
                    <Input
                      id="apiKey"
                      type={showApiKey ? 'text' : 'password'}
                      value={settings.apiKey}
                      onChange={(e) => setSettings({ ...settings, apiKey: e.target.value })}
                      className="pr-10 bg-background text-foreground border-border"
                    />
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      className="absolute right-0 top-0 h-full bg-transparent text-foreground hover:bg-muted"
                      onClick={() => setShowApiKey(!showApiKey)}
                    >
                      {showApiKey ? (
                        <EyeOff className="w-4 h-4" strokeWidth={1.5} />
                      ) : (
                        <Eye className="w-4 h-4" strokeWidth={1.5} />
                      )}
                    </Button>
                  </div>
                  <p className="text-xs text-muted-foreground">
                    Your API key for external integrations
                  </p>
                </div>

                <div className="space-y-2">
                  <Label htmlFor="storagePath" className="text-foreground">Model Storage Path</Label>
                  <Input
                    id="storagePath"
                    value={settings.storagePath}
                    onChange={(e) => setSettings({ ...settings, storagePath: e.target.value })}
                    className="bg-background text-foreground border-border"
                  />
                  <p className="text-xs text-muted-foreground">
                    Directory where trained models are stored
                  </p>
                </div>
              </CardContent>
            </Card>

            {/* Model Tuning */}
            <Card className="bg-card text-card-foreground border-border">
              <CardHeader>
                <CardTitle className="text-foreground">Model Tuning</CardTitle>
              </CardHeader>
              <CardContent className="space-y-6">
                <div className="flex items-center justify-between">
                  <div className="space-y-0.5">
                    <Label htmlFor="autoRetrain" className="text-foreground">Auto-Retrain</Label>
                    <p className="text-xs text-muted-foreground">
                      Automatically schedule retraining on new datasets
                    </p>
                  </div>
                  <Switch
                    id="autoRetrain"
                    checked={settings.autoRetrain}
                    onCheckedChange={(checked) => setSettings({ ...settings, autoRetrain: checked })}
                  />
                </div>

                <Separator />

                <div className="space-y-2">
                  <Label htmlFor="confidenceThreshold" className="text-foreground">
                    Global Confidence Threshold ({settings.confidenceThreshold}%)
                  </Label>
                  <input
                    id="confidenceThreshold"
                    type="range"
                    min="0"
                    max="99"
                    value={settings.confidenceThreshold}
                    onChange={(e) => setSettings({ ...settings, confidenceThreshold: parseInt(e.target.value) })}
                    className="w-full h-2 bg-muted rounded-lg appearance-none cursor-pointer accent-primary"
                  />
                  <p className="text-xs text-muted-foreground">
                    System-wide minimum confidence. Current overrides: 0.15 (YOLO)
                  </p>
                </div>
              </CardContent>
            </Card>

            {/* System Status */}
            <Card className="bg-card text-card-foreground border-border">
              <CardHeader>
                <CardTitle className="text-foreground">System Status</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Training Status</span>
                  <span className="text-success font-medium animate-pulse">
                    {trainingStatusText}
                  </span>
                </div>
                <Separator />
                <div className="flex justify-between">
                  <span className="text-muted-foreground">Active Model</span>
                  <span className="text-foreground font-medium">{activeModelText}</span>
                </div>
              </CardContent>
            </Card>
          </div>

          <div className="flex justify-end">
            <Button
              className="bg-primary text-primary-foreground hover:bg-primary/90"
              onClick={handleSave}
            >
              <Save className="w-5 h-5 mr-2" strokeWidth={1.5} />
              Save Changes
            </Button>
          </div>
        </TabsContent>

        <TabsContent value="models">
          <ModelManagement />
        </TabsContent>
      </Tabs>
    </div>
  );
}
