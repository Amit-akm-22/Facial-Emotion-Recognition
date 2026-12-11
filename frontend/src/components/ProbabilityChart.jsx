import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatEmotionLabel, getEmotionColor } from "../constants/emotions";

export default function ProbabilityChart({ probabilities = {}, height = 240 }) {
  const data = Object.entries(probabilities)
    .map(([emotion, prob]) => ({
      emotion,
      name: formatEmotionLabel(emotion),
      percentage: Number((prob * 100).toFixed(2)),
    }))
    .sort((a, b) => b.percentage - a.percentage);

  if (data.length === 0) {
    return null;
  }

  return (
    <div style={{ width: "100%", height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 24, left: 16, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} horizontal={false} />
          <XAxis
            type="number"
            domain={[0, 100]}
            tickFormatter={(val) => `${val}%`}
            tick={{ fontSize: 12, fill: "#64748b" }}
          />
          <YAxis
            type="category"
            dataKey="name"
            width={74}
            tick={{ fontSize: 12, fill: "#64748b" }}
          />
          <Tooltip
            formatter={(value) => [`${value}%`, "Model Probability"]}
            contentStyle={{
              borderRadius: "0.5rem",
              border: "1px solid #334155",
              backgroundColor: "#0f172a",
              color: "#f8fafc",
              fontSize: "12px",
            }}
          />
          <Bar dataKey="percentage" radius={[0, 6, 6, 0]} barSize={18}>
            {data.map((entry) => (
              <Cell key={entry.emotion} fill={getEmotionColor(entry.emotion)} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
