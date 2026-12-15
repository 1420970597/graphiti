import { action, createLibrary, defineComponent, useTriggerAction } from '@openuidev/react-lang'
import { z } from 'zod/v4'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from '@openuidev/react-ui/Table'
import { Tag } from '@openuidev/react-ui/Tag'

const Stack = defineComponent({
  name: 'Stack',
  description: 'Compact vertical layout for operational information.',
  props: z.object({ children: z.array(z.any()) }),
  component: ({ props, renderNode }) => <div className="openui-generated-stack">{renderNode(props.children)}</div>,
})

const TextContent = defineComponent({
  name: 'TextContent',
  description: 'A short status or explanatory text line.',
  props: z.object({
    text: z.string(),
    size: z.enum(['small', 'medium', 'large']).optional(),
  }),
  component: ({ props }) => <p className={`openui-generated-text ${props.size ?? 'medium'}`}>{props.text}</p>,
})

const Status = defineComponent({
  name: 'Status',
  description: 'A compact status label.',
  props: z.object({
    text: z.string(),
    variant: z.enum(['neutral', 'info', 'success', 'warning', 'danger']).optional(),
  }),
  component: ({ props }) => <Tag size="sm" variant={props.variant ?? 'neutral'} text={props.text} />,
})

const Notice = defineComponent({
  name: 'Notice',
  description: 'A concise operational notice.',
  props: z.object({
    title: z.string().optional(),
    description: z.string(),
    variant: z.enum(['info', 'warning', 'danger', 'success', 'neutral']).optional(),
  }),
  component: ({ props }) => <Callout title={props.title} description={props.description} variant={props.variant ?? 'info'} />,
})

const DataTable = defineComponent({
  name: 'DataTable',
  description: 'A read-only table with column labels and string cell values.',
  props: z.object({
    columns: z.array(z.string()).min(1).max(8),
    rows: z.array(z.array(z.string())),
  }),
  component: ({ props }) => <Table className="ops-table">
    <TableHeader><TableRow>{props.columns.map((column, index) => <TableHead key={`${index}-${column}`}>{column}</TableHead>)}</TableRow></TableHeader>
    <TableBody>{props.rows.map((row, rowIndex) => <TableRow key={rowIndex}>{props.columns.map((_, columnIndex) => <TableCell key={columnIndex}>{row[columnIndex] ?? ''}</TableCell>)}</TableRow>)}</TableBody>
  </Table>,
})

const ActionButton = defineComponent({
  name: 'ActionButton',
  description: 'A button that emits a structured OpenUI action for the host to handle.',
  props: z.object({
    label: z.string(),
    variant: z.enum(['primary', 'secondary', 'tertiary']).optional(),
    action: action().optional(),
  }),
  component: ({ props }) => {
    const triggerAction = useTriggerAction()
    return <Button variant={props.variant ?? 'secondary'} onClick={() => triggerAction(props.label, undefined, props.action)}>{props.label}</Button>
  },
})

export const businessOpenUILibrary = createLibrary({
  root: 'Stack',
  components: [Stack, TextContent, Status, Notice, DataTable, ActionButton],
})
