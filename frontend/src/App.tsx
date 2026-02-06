import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { AppShell } from './components/AppShell';
import { Dashboard } from './pages/Dashboard';
import { UploadPredict } from './pages/UploadPredict';
import { Analytics } from './pages/Analytics';
import { ModelManagement } from './pages/ModelManagement';
import { Settings } from './pages/Settings';
import { Toaster } from '@/components/ui/toaster';

function App() {
  return (
    <Router>
      <AppShell>
        <Routes>
          <Route path="/" element={<Navigate to="/dashboard" replace />} />
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/upload" element={<UploadPredict />} />
          <Route path="/analytics" element={<Analytics />} />
          <Route path="/model-management" element={<ModelManagement />} />
          <Route path="/settings" element={<Settings />} />
        </Routes>
      </AppShell>
      <Toaster />
    </Router>
  );
}

export default App;
