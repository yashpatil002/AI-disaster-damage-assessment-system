import { Routes, Route, Navigate } from 'react-router-dom'
import MainLayout from './layouts/MainLayout.jsx'
import Dashboard from './pages/Dashboard.jsx'
import NewAssessment from './pages/NewAssessment.jsx'
import ImageAnalysis from './pages/ImageAnalysis.jsx'
import AssessmentResults from './pages/AssessmentResults.jsx'
import Compare from './pages/Compare.jsx'
import MapPage from './pages/MapPage.jsx'
import History from './pages/History.jsx'
import Reports from './pages/Reports.jsx'
import About from './pages/About.jsx'

export default function App() {
  return (
    <Routes>
      <Route element={<MainLayout />}>
        <Route path="/" element={<Dashboard />} />
        <Route path="/new-assessment" element={<NewAssessment />} />
        <Route path="/analysis/:id" element={<ImageAnalysis />} />
        <Route path="/results" element={<ImageAnalysis />} />
        <Route path="/results/:id" element={<AssessmentResults />} />
        <Route path="/compare" element={<Compare />} />
        <Route path="/map" element={<MapPage />} />
        <Route path="/history" element={<History />} />
        <Route path="/reports" element={<Reports />} />
        <Route path="/about" element={<About />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}
