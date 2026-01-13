import { Route, Routes } from 'react-router-dom';

import { Layout } from './components/Layout';
import { Overview } from './pages/Overview';
import { Providers } from './pages/Providers';
import { Workers } from './pages/Workers';

function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<Overview />} />
        <Route path="/providers" element={<Providers />} />
        <Route path="/workers" element={<Workers />} />
      </Routes>
    </Layout>
  );
}

export default App;
