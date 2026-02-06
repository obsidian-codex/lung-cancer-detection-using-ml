/**
 * Nodule Results Table Component
 * ------------------------------
 * Displays detected nodules with location, size, and malignancy risk.
 */

import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { MapPin, AlertTriangle, CheckCircle2, AlertCircle } from 'lucide-react';

interface NoduleResult {
    id: string;
    location: { x: number; y: number; z: number };
    size: number;
    malignancyRisk: number;
    confidence: number;
    explanation: string;
}

interface NoduleResultsTableProps {
    nodules: NoduleResult[];
    onNoduleSelect?: (nodule: NoduleResult) => void;
    selectedNoduleId?: string;
}

export function NoduleResultsTable({
    nodules,
    onNoduleSelect,
    selectedNoduleId,
}: NoduleResultsTableProps) {
    // Get risk level styling
    const getRiskBadge = (risk: number) => {
        if (risk >= 0.7) {
            return (
                <span className="inline-flex items-center gap-1 px-2 py-1 rounded-full text-xs font-medium bg-destructive/20 text-destructive">
                    <AlertTriangle className="w-3 h-3" />
                    Elevated ({(risk * 100).toFixed(0)}%)
                </span>
            );
        } else if (risk >= 0.4) {
            return (
                <span className="inline-flex items-center gap-1 px-2 py-1 rounded-full text-xs font-medium bg-warning/20 text-warning">
                    <AlertCircle className="w-3 h-3" />
                    Medium ({(risk * 100).toFixed(0)}%)
                </span>
            );
        } else {
            return (
                <span className="inline-flex items-center gap-1 px-2 py-1 rounded-full text-xs font-medium bg-success/20 text-success">
                    <CheckCircle2 className="w-3 h-3" />
                    Low ({(risk * 100).toFixed(0)}%)
                </span>
            );
        }
    };

    if (nodules.length === 0) {
        return (
            <Card className="bg-card text-card-foreground border-border">
                <CardHeader>
                    <CardTitle className="text-foreground">Detected Nodules</CardTitle>
                </CardHeader>
                <CardContent>
                    <div className="text-center py-8 text-muted-foreground">
                        <CheckCircle2 className="w-12 h-12 mx-auto mb-4 text-success" />
                        <p>No nodules detected in this scan</p>
                    </div>
                </CardContent>
            </Card>
        );
    }

    return (
        <Card className="bg-card text-card-foreground border-border">
            <CardHeader>
                <CardTitle className="text-foreground flex items-center justify-between">
                    <span>Detected Nodules</span>
                    <span className="text-sm font-normal text-muted-foreground">
                        {nodules.length} found
                    </span>
                </CardTitle>
            </CardHeader>
            <CardContent>
                <div className="space-y-3">
                    {nodules.map((nodule) => (
                        <div
                            key={nodule.id}
                            className={`p-4 rounded-lg border transition-colors cursor-pointer ${selectedNoduleId === nodule.id
                                ? 'border-primary bg-primary/5'
                                : 'border-border hover:border-primary/50 hover:bg-muted/50'
                                }`}
                            onClick={() => onNoduleSelect?.(nodule)}
                        >
                            {/* Header Row */}
                            <div className="flex items-center justify-between mb-3">
                                <div className="flex items-center gap-2">
                                    <MapPin className="w-4 h-4 text-muted-foreground" />
                                    <span className="font-medium text-foreground">
                                        Nodule #{nodule.id.split('_')[1] || nodule.id}
                                    </span>
                                </div>
                                {getRiskBadge(nodule.malignancyRisk)}
                            </div>

                            {/* Details Grid */}
                            <div className="grid grid-cols-3 gap-4 text-sm mb-3">
                                <div>
                                    <span className="text-muted-foreground block">Location</span>
                                    <span className="text-foreground font-mono">
                                        ({nodule.location.x.toFixed(1)}, {nodule.location.y.toFixed(1)}, {nodule.location.z.toFixed(1)})
                                    </span>
                                </div>
                                <div>
                                    <span className="text-muted-foreground block">Size</span>
                                    <span className="text-foreground">
                                        {nodule.size.toFixed(1)} mm
                                    </span>
                                </div>
                                <div>
                                    <span className="text-muted-foreground block">Confidence</span>
                                    <span className="text-foreground">
                                        {(nodule.confidence * 100).toFixed(0)}%
                                    </span>
                                </div>
                            </div>

                            {/* Explanation */}
                            <div className="text-sm text-muted-foreground bg-muted/30 p-2 rounded">
                                <span className="font-medium text-foreground">Model Output: </span>
                                {nodule.explanation}
                            </div>
                        </div>
                    ))}
                </div>
            </CardContent>
        </Card>
    );
}

export default NoduleResultsTable;
