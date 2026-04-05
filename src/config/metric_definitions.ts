import metricDefinitions from "./metric_definitions.json";

export type MetricDefinition = (typeof metricDefinitions)[keyof typeof metricDefinitions];
export const METRIC_DEFINITIONS = metricDefinitions;
export default METRIC_DEFINITIONS;
