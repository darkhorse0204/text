document.addEventListener('DOMContentLoaded', async () => {
    try {
        const data = await fetchApi('/cost');

        // Headline stats
        document.getElementById('stat-cheap-latency').textContent = `${data.latency_ms.cheap_path_total.toFixed(1)} ms`;
        document.getElementById('stat-full-latency').textContent = `${data.latency_ms.full_ensemble_total.toFixed(1)} ms`;
        document.getElementById('stat-model-size').textContent = `${data.model.size_mb.toFixed(2)} MB`;
        const throughput = data.throughput_estimate_per_second.cheap_path;
        document.getElementById('stat-throughput').textContent = throughput ? `${throughput}/s` : '--';

        // Latency breakdown
        document.getElementById('lat-stylometric').textContent = `${data.latency_ms.stylometric_signal.toFixed(2)} ms`;
        document.getElementById('lat-linguistic').textContent = `${data.latency_ms.linguistic_signal.toFixed(2)} ms`;
        document.getElementById('lat-perplexity').textContent = data.latency_ms.perplexity_available
            ? `${data.latency_ms.perplexity_signal.toFixed(2)} ms`
            : 'unavailable (torch/transformers not installed)';
        document.getElementById('lat-cheap-total').textContent = `${data.latency_ms.cheap_path_total.toFixed(2)} ms`;
        document.getElementById('lat-full-total').textContent = `${data.latency_ms.full_ensemble_total.toFixed(2)} ms`;

        // Compute & memory
        document.getElementById('compute-gpu').textContent = data.compute.gpu_used ? 'Yes' : 'No';
        document.getElementById('compute-memory').textContent = data.compute.process_memory_mb
            ? `${data.compute.process_memory_mb} MB`
            : 'unavailable (psutil not installed)';
        document.getElementById('compute-features').textContent = data.model.feature_dimensionality;
        document.getElementById('compute-classifier').textContent = data.model.classifier;
        document.getElementById('compute-gpu-note').textContent = data.compute.gpu_note;

        // Energy estimate
        document.getElementById('energy-method').textContent = `Method: ${data.energy_estimate_joules_per_request.method}.`;
        document.getElementById('energy-cheap').textContent = `${data.energy_estimate_joules_per_request.cheap_path} J`;
        document.getElementById('energy-full').textContent = `${data.energy_estimate_joules_per_request.full_ensemble} J`;

        // Rationale
        document.getElementById('design-rationale').textContent = data.design_rationale;
    } catch (error) {
        console.error('Failed to load cost metrics:', error);
    }
});
