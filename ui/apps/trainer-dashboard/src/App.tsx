import { Route, Routes } from 'react-router-dom';

import { Layout } from './components/Layout';
import { RunDetail } from './pages/RunDetail';
import { Runs } from './pages/Runs';

function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<Runs />} />
        <Route path="/runs" element={<Runs />} />
        <Route path="/runs/:runId" element={<RunDetail />} />
      </Routes>
    </Layout>
  );
}

export default App;
