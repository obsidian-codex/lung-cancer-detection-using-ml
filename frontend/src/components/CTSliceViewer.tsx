/**
 * CT Slice Viewer Component
 * -------------------------
 * Interactive viewer for navigating CT scan slices with nodule overlays.
 */

import { useState, useEffect, useRef } from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { ZoomIn, ZoomOut, RotateCcw, Eye, EyeOff, ChevronLeft, ChevronRight } from 'lucide-react';

interface NoduleOverlay {
    id: string;
    sliceIndex: number;
    x: number;
    y: number;
    width: number;
    height: number;
    malignancyRisk: number;
}

interface CTSliceViewerProps {
    slices: string[];  // Base64 encoded slice images
    currentSlice: number;
    onSliceChange: (index: number) => void;
    noduleOverlays?: NoduleOverlay[];
    onNoduleClick?: (noduleId: string) => void;
    showHeatmap?: boolean;
    heatmapData?: string;  // Base64 encoded heatmap overlay
}

export function CTSliceViewer({
    slices,
    currentSlice,
    onSliceChange,
    noduleOverlays = [],
    onNoduleClick,
    showHeatmap = false,
    heatmapData,
}: CTSliceViewerProps) {
    const [zoom, setZoom] = useState(1);
    const [showOverlays, setShowOverlays] = useState(true);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const containerRef = useRef<HTMLDivElement>(null);

    // Get overlays for current slice
    const currentOverlays = noduleOverlays.filter(n => n.sliceIndex === currentSlice);

    // Keyboard navigation
    useEffect(() => {
        const handleKeyDown = (e: KeyboardEvent) => {
            if (e.key === 'ArrowLeft' && currentSlice > 0) {
                onSliceChange(currentSlice - 1);
            } else if (e.key === 'ArrowRight' && currentSlice < slices.length - 1) {
                onSliceChange(currentSlice + 1);
            }
        };

        window.addEventListener('keydown', handleKeyDown);
        return () => window.removeEventListener('keydown', handleKeyDown);
    }, [currentSlice, slices.length, onSliceChange]);

    // Render canvas
    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas || slices.length === 0) return;

        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        const img = new Image();
        img.onload = () => {
            canvas.width = img.width;
            canvas.height = img.height;

            // Clear and draw slice
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(img, 0, 0);

            // Draw heatmap overlay if enabled
            if (showHeatmap && heatmapData) {
                const heatmapImg = new Image();
                heatmapImg.onload = () => {
                    ctx.globalAlpha = 0.5;
                    ctx.drawImage(heatmapImg, 0, 0);
                    ctx.globalAlpha = 1.0;
                };
                heatmapImg.src = heatmapData;
            }

            // Draw nodule overlays
            if (showOverlays) {
                currentOverlays.forEach(nodule => {
                    // Color based on malignancy risk
                    const risk = nodule.malignancyRisk;
                    let color = 'rgba(34, 197, 94, 0.8)';  // Green for low risk
                    if (risk > 0.7) {
                        color = 'rgba(239, 68, 68, 0.8)';  // Red for high risk
                    } else if (risk > 0.4) {
                        color = 'rgba(234, 179, 8, 0.8)';  // Yellow for medium
                    }

                    ctx.strokeStyle = color;
                    ctx.lineWidth = 2;
                    ctx.strokeRect(nodule.x, nodule.y, nodule.width, nodule.height);

                    // Label
                    ctx.fillStyle = color;
                    ctx.font = '12px Inter, sans-serif';
                    ctx.fillText(`${(risk * 100).toFixed(0)}%`, nodule.x, nodule.y - 4);
                });
            }
        };
        img.src = slices[currentSlice] || '';
    }, [currentSlice, slices, showOverlays, showHeatmap, heatmapData, currentOverlays]);

    const handleZoomIn = () => setZoom(z => Math.min(z + 0.25, 3));
    const handleZoomOut = () => setZoom(z => Math.max(z - 0.25, 0.5));
    const handleResetZoom = () => setZoom(1);

    return (
        <Card className="bg-card text-card-foreground border-border">
            <CardHeader className="flex flex-row items-center justify-between py-3">
                <CardTitle className="text-foreground text-lg">CT Slice Viewer</CardTitle>
                <div className="flex items-center gap-2">
                    <Button
                        variant="outline"
                        size="icon"
                        onClick={handleZoomOut}
                        className="h-8 w-8"
                    >
                        <ZoomOut className="h-4 w-4" />
                    </Button>
                    <span className="text-sm text-muted-foreground w-12 text-center">
                        {(zoom * 100).toFixed(0)}%
                    </span>
                    <Button
                        variant="outline"
                        size="icon"
                        onClick={handleZoomIn}
                        className="h-8 w-8"
                    >
                        <ZoomIn className="h-4 w-4" />
                    </Button>
                    <Button
                        variant="outline"
                        size="icon"
                        onClick={handleResetZoom}
                        className="h-8 w-8"
                    >
                        <RotateCcw className="h-4 w-4" />
                    </Button>
                    <Button
                        variant="outline"
                        size="icon"
                        onClick={() => setShowOverlays(!showOverlays)}
                        className="h-8 w-8"
                    >
                        {showOverlays ? <Eye className="h-4 w-4" /> : <EyeOff className="h-4 w-4" />}
                    </Button>
                </div>
            </CardHeader>
            <CardContent className="space-y-4">
                {/* Canvas Container */}
                <div
                    ref={containerRef}
                    className="relative bg-black rounded-lg overflow-hidden flex items-center justify-center"
                    style={{ minHeight: '400px' }}
                >
                    {slices.length > 0 ? (
                        <canvas
                            ref={canvasRef}
                            style={{
                                transform: `scale(${zoom})`,
                                transformOrigin: 'center',
                                maxWidth: '100%',
                                maxHeight: '400px',
                            }}
                            className="transition-transform duration-200"
                        />
                    ) : (
                        <div className="text-muted-foreground">No CT data loaded</div>
                    )}
                </div>

                {/* Slice Navigation */}
                <div className="flex items-center gap-4">
                    <Button
                        variant="outline"
                        size="icon"
                        onClick={() => onSliceChange(Math.max(0, currentSlice - 1))}
                        disabled={currentSlice === 0}
                    >
                        <ChevronLeft className="h-4 w-4" />
                    </Button>

                    <div className="flex-1">
                        <input
                            type="range"
                            min={0}
                            max={Math.max(0, slices.length - 1)}
                            value={currentSlice}
                            onChange={(e) => onSliceChange(parseInt(e.target.value))}
                            className="w-full h-2 bg-muted rounded-lg appearance-none cursor-pointer accent-primary"
                        />
                    </div>

                    <Button
                        variant="outline"
                        size="icon"
                        onClick={() => onSliceChange(Math.min(slices.length - 1, currentSlice + 1))}
                        disabled={currentSlice >= slices.length - 1}
                    >
                        <ChevronRight className="h-4 w-4" />
                    </Button>

                    <span className="text-sm text-muted-foreground w-24 text-right">
                        Slice {currentSlice + 1} / {slices.length}
                    </span>
                </div>

                {/* Nodule Count */}
                {currentOverlays.length > 0 && (
                    <div className="text-sm text-muted-foreground">
                        {currentOverlays.length} nodule{currentOverlays.length !== 1 ? 's' : ''} on this slice
                    </div>
                )}
            </CardContent>
        </Card>
    );
}

export default CTSliceViewer;
