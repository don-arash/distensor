import { Route, Routes } from 'react-router-dom';

import { Layout } from './components/Layout';
import { Dashboard } from './pages/Dashboard';
import { Earnings } from './pages/Earnings';
import { Workers } from './pages/Workers';

function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<Dashboard />} />
        <Route path="/workers" element={<Workers />} />
        <Route path="/earnings" element={<Earnings />} />
      </Routes>
    </Layout>
  );
}

export default App;
