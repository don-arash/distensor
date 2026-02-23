# Distensor Dashboard

This is the frontend dashboard for Distensor, a decentralized distributed training framework.

## Getting Started

### Prerequisites

- [Bun](https://bun.sh) (v1.0.0 or later)

### Installation

1. Navigate to the dashboard directory:
   ```bash
   cd dashboard
   ```

2. Install dependencies:
   ```bash
   bun install
   ```

   You will need to install the following packages if they are not already:
   ```bash
   bun add lucide-react clsx tailwind-merge framer-motion recharts
   ```

### Running the Development Server

```bash
bun dev
```

Open [http://localhost:3000](http://localhost:3000) with your browser to see the result.

### Configuration

The dashboard is configured to proxy API requests to `http://localhost:3001` by default. You can change this in `next.config.ts`.

## Features

- **Dashboard**: Overview of cluster status, active workers, and running jobs.
- **Jobs**: Monitor training jobs, view progress and logs.
- **Workers**: Manage compute nodes, view hardware specs and reliability scores.
- **Verification**: (Coming soon) Peer verification status and dispute resolution.
