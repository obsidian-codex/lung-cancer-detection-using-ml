/**
 * Explainability Panel Component
 * ------------------------------
 * Displays Grad-CAM heatmap and AI explanation for model predictions.
 */

import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Switch } from '@/components/ui/switch';
import { Label } from '@/components/ui/label';
import { Brain, Eye, Info, AlertTriangle } from 'lucide-react';

interface ExplainabilityPanelProps {
    visible: boolean;
    onToggle: (visible: boolean) => void;
    heatmapIntensity: number;
    onIntensityChange: (intensity: number) => void;
    explanation?: {
        risk_factors: string[];
        confidence_breakdown: {
            morphology: number;
            texture: number;
            location: number;
        };
        recommendation: string;
    };
}

export function ExplainabilityPanel({
    visible,
    onToggle,
    heatmapIntensity,
    onIntensityChange,
    explanation,
}: ExplainabilityPanelProps) {
    return (
        <Card className="bg-card text-card-foreground border-border">
            <CardHeader>
                <CardTitle className="text-foreground flex items-center gap-2">
                    <Brain className="w-5 h-5 text-primary" />
                    AI Explainability
                </CardTitle>
            </CardHeader>
            <CardContent className="space-y-6">
                {/* Heatmap Toggle */}
                <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                        <Eye className="w-4 h-4 text-muted-foreground" />
                        <Label htmlFor="heatmap-toggle" className="text-foreground">
                            Show Attention Heatmap
                        </Label>
                    </div>
                    <Switch
                        id="heatmap-toggle"
                        checked={visible}
                        onCheckedChange={onToggle}
                    />
                </div>

                {/* Heatmap Intensity Slider */}
                {visible && (
                    <div className="space-y-2">
                        <Label className="text-foreground">
                            Heatmap Intensity ({(heatmapIntensity * 100).toFixed(0)}%)
                        </Label>
                        <input
                            type="range"
                            min={0}
                            max={100}
                            value={heatmapIntensity * 100}
                            onChange={(e) => onIntensityChange(parseInt(e.target.value) / 100)}
                            className="w-full h-2 bg-muted rounded-lg appearance-none cursor-pointer accent-primary"
                        />
                        <p className="text-xs text-muted-foreground">
                            Highlighted regions indicate where the model focused during prediction.
                            These are qualitative visualizations and do not represent calibrated probabilities.
                        </p>
                    </div>
                )}

                {/* Explanation Section */}
                {explanation && (
                    <>
                        {/* Risk Factors */}
                        <div className="space-y-2">
                            <div className="flex items-center gap-2">
                                <AlertTriangle className="w-4 h-4 text-warning" />
                                <Label className="text-foreground font-medium">Features Identified</Label>
                            </div>
                            <ul className="space-y-1 ml-6">
                                {explanation.risk_factors.map((factor, i) => (
                                    <li key={i} className="text-sm text-muted-foreground list-disc">
                                        {factor}
                                    </li>
                                ))}
                            </ul>
                        </div>

                        {/* Confidence Breakdown */}
                        <div className="space-y-3">
                            <div className="flex items-center gap-2">
                                <Info className="w-4 h-4 text-tertiary" />
                                <Label className="text-foreground font-medium">Feature Analysis</Label>
                            </div>

                            <div className="space-y-2">
                                <div>
                                    <div className="flex justify-between text-sm mb-1">
                                        <span className="text-muted-foreground">Morphology</span>
                                        <span className="text-foreground">{(explanation.confidence_breakdown.morphology * 100).toFixed(0)}%</span>
                                    </div>
                                    <div className="h-2 bg-muted rounded-full overflow-hidden">
                                        <div
                                            className="h-full bg-primary rounded-full transition-all"
                                            style={{ width: `${explanation.confidence_breakdown.morphology * 100}%` }}
                                        />
                                    </div>
                                </div>

                                <div>
                                    <div className="flex justify-between text-sm mb-1">
                                        <span className="text-muted-foreground">Texture</span>
                                        <span className="text-foreground">{(explanation.confidence_breakdown.texture * 100).toFixed(0)}%</span>
                                    </div>
                                    <div className="h-2 bg-muted rounded-full overflow-hidden">
                                        <div
                                            className="h-full bg-tertiary rounded-full transition-all"
                                            style={{ width: `${explanation.confidence_breakdown.texture * 100}%` }}
                                        />
                                    </div>
                                </div>

                                <div>
                                    <div className="flex justify-between text-sm mb-1">
                                        <span className="text-muted-foreground">Location</span>
                                        <span className="text-foreground">{(explanation.confidence_breakdown.location * 100).toFixed(0)}%</span>
                                    </div>
                                    <div className="h-2 bg-muted rounded-full overflow-hidden">
                                        <div
                                            className="h-full bg-warning rounded-full transition-all"
                                            style={{ width: `${explanation.confidence_breakdown.location * 100}%` }}
                                        />
                                    </div>
                                </div>
                            </div>
                        </div>

                        {/* Suggested Follow-up */}
                        <div className="p-4 bg-primary/5 border border-primary/20 rounded-lg">
                            <p className="text-sm font-medium text-foreground mb-1">Suggested Follow-up</p>
                            <p className="text-sm text-muted-foreground">{explanation.recommendation}</p>
                            <p className="text-xs text-muted-foreground mt-2 italic">This is an automated suggestion, not a clinical recommendation.</p>
                        </div>
                    </>
                )}

                {/* Disclaimer */}
                <div className="text-xs text-muted-foreground bg-muted/50 p-3 rounded-lg space-y-1">
                    <p><strong>Important:</strong> This is a research prototype for educational purposes only.</p>
                    <p>Outputs are model predictions, not clinical diagnoses. All findings require review by a qualified radiologist before any clinical decision.</p>
                </div>
            </CardContent>
        </Card>
    );
}

export default ExplainabilityPanel;
