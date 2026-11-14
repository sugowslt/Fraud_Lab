package com.sugowslt.fraudlab.fiveclass

import com.sugowslt.fraudlab.CardCalendarCandidateRepository
import com.sugowslt.fraudlab.CardCalendarTransaction
import java.net.URI
import java.sql.Blob
import java.nio.ByteBuffer
import java.nio.charset.CodingErrorAction
import tools.jackson.databind.JsonNode
import tools.jackson.databind.cfg.JsonNodeFeature
import java.security.MessageDigest
import java.util.HexFormat
import java.util.UUID
import org.springframework.beans.factory.annotation.Value
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty
import org.springframework.dao.DuplicateKeyException
import org.springframework.jdbc.core.JdbcTemplate
import org.springframework.jdbc.datasource.DataSourceTransactionManager
import org.springframework.stereotype.Repository
import org.springframework.transaction.support.TransactionTemplate
import jakarta.annotation.PreDestroy

internal data class AnalysisCommand(val key: String, val transaction: CardCalendarTransaction, val policyId: String)
internal sealed interface AnalysisOutcome {
    data class Complete(val body: ByteArray) : AnalysisOutcome
    data object Conflict : AnalysisOutcome
    data object Unavailable : AnalysisOutcome
    data object TooLarge : AnalysisOutcome
    data object BadUpstream : AnalysisOutcome
}

internal data class SavedPageRequest(val limit: Int, val after: String?)
internal sealed interface SavedInput {
    val id: String
    data class Available(override val id: String, val transaction: Map<String, String?>) : SavedInput
    data class Corrupt(override val id: String) : SavedInput
}
internal data class SavedPage(val records: List<SavedInput>, val nextCursor: String?)
internal data class SavedRecord(val transaction: Map<String, String?>, val analysis: JsonNode)

@Repository
@ConditionalOnProperty(name = ["fraud.card-fiveclass.enabled"], havingValue = "true")
class CardFiveClassAnalysisRepository(
    private val jdbc: JdbcTemplate,
    private val reference: CardCalendarCandidateRepository,
    @Value("\${fraud.card-fiveclass.model-url:http://127.0.0.1:18081}") endpoint: String,
) {
    private val client = CardFiveClassClient(URI.create(endpoint))
    private val tx = TransactionTemplate(DataSourceTransactionManager(requireNotNull(jdbc.dataSource)))
    private data class Row(val id: String, val token: String, val state: String, val binding: ByteArray, val response: ByteArray?)

    init {
        jdbc.execute("""CREATE TABLE IF NOT EXISTS card_fiveclass_analysis(
            id VARCHAR(36) PRIMARY KEY, request_key VARCHAR(64) NOT NULL UNIQUE,
            owner_token VARCHAR(36) NOT NULL, state VARCHAR(16) NOT NULL, lease_until TIMESTAMP NOT NULL,
            binding BLOB NOT NULL, binding_sha256 VARCHAR(64) NOT NULL,
            dataset_id VARCHAR(64), months CLOB, event_ids CLOB, model_request BLOB,
            model_request_sha256 VARCHAR(64), upstream BLOB, upstream_sha256 VARCHAR(64),
            status INT, content_type VARCHAR(128), response BLOB)""")
    }

    private fun hash(bytes: ByteArray): String = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes))
    private fun row(key: String): Row? = jdbc.query("SELECT id,owner_token,state,binding,response FROM card_fiveclass_analysis WHERE request_key=?",
        { rs, _ -> Row(rs.getString(1),rs.getString(2),rs.getString(3),rs.getBytes(4),rs.getBytes(5)) }, key).singleOrNull()
    internal fun find(id: String): ByteArray? = jdbc.query("SELECT response FROM card_fiveclass_analysis WHERE id=? AND state='COMPLETED'",
        { rs, _ -> rs.getBytes(1) }, id).singleOrNull()?.copyOf()

    private val retainedReader = mapper.reader().with(JsonNodeFeature.USE_BIG_DECIMAL_FOR_FLOATS)

    private fun bounded(blob: Blob?, limit: Int): ByteArray {
        require(blob != null && blob.length() <= limit.toLong())
        return blob.binaryStream.use { input -> input.readNBytes(limit + 1).also { require(it.size <= limit) } }
    }

    private fun strictJson(bytes: ByteArray): JsonNode {
        try {
            val text = Charsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT).decode(ByteBuffer.wrap(bytes)).toString()
            return mapper.createParser(text).use { parser ->
                val node: JsonNode = retainedReader.readTree(parser)
                require(parser.nextToken() == null)
                node
            }
        } catch (e: Exception) { throw IllegalArgumentException("Invalid retained JSON", e) }
    }

    private fun binding(blob: Blob?, expectedHash: String?): Pair<Map<String, String?>, String> {
        val bytes = bounded(blob, 65536)
        require(hash(bytes) == expectedHash)
        val root = strictJson(bytes)
        require(root.isArray && root.size() == 5 && root[0].isString && root[0].stringValue() == "fiveclass-analysis-v1" &&
            root[1].isString && root[1].stringValue() == "/api/card/fiveclass-candidate/analyses")
        require(root[2] == mapper.valueToTree<JsonNode>(CardFiveClassCodec.identities))
        require(root[3].isString && root[3].stringValue() in CardFiveClassCodec.policyIds)
        val values = root[4]
        require(values.isArray && values.size() == CardCalendarTransaction.fields.size)
        val fields = CardCalendarTransaction.fields.mapIndexed { index, name ->
            val value = values[index]
            require(value.isNull || value.isString)
            name to if (value.isNull) null else value.stringValue()
        }.toMap()
        val parsed = CardCalendarTransaction.parse(mapper.valueToTree(fields))
        require(parsed != null && parsed.fields == fields)
        return fields to root[3].stringValue()
    }

    internal fun page(request: SavedPageRequest): SavedPage {
        val rows = jdbc.query("""SELECT id,binding,binding_sha256 FROM card_fiveclass_analysis
            WHERE state='COMPLETED' AND (? IS NULL OR id>?) ORDER BY id LIMIT ?""", { rs, _ ->
            val id = rs.getString(1)
            try { SavedInput.Available(id, binding(rs.getBlob(2), rs.getString(3)).first) }
            catch (_: IllegalArgumentException) { SavedInput.Corrupt(id) }
        }, request.after, request.after, request.limit + 1)
        val records = rows.take(request.limit)
        return SavedPage(records, if (rows.size > request.limit) "v1:" + records.last().id else null)
    }

    internal fun record(id: String): SavedRecord? = jdbc.query("""SELECT binding,binding_sha256,response,upstream,upstream_sha256
        FROM card_fiveclass_analysis WHERE id=? AND state='COMPLETED'""", { rs, _ ->
        val (fields, policy) = binding(rs.getBlob(1), rs.getString(2))
        val analysis = strictJson(bounded(rs.getBlob(3), 131072))
        require(analysis.isObject && analysis.properties().map { it.key }.toSet() ==
            setOf("id", "policyId", "alert", "referenceDatasetId", "historyCount", "modelResult"))
        require(analysis["id"].isString && analysis["id"].stringValue() == id &&
            analysis["policyId"].isString && analysis["policyId"].stringValue() == policy &&
            analysis["alert"].isBoolean && analysis["referenceDatasetId"].isString &&
            analysis["referenceDatasetId"].stringValue().matches(Regex("[0-9a-f]{64}")) &&
            analysis["historyCount"].isIntegralNumber && analysis["historyCount"].canConvertToLong() &&
            analysis["historyCount"].longValue() in 0L..40000L)
        val upstream = bounded(rs.getBlob(4), 65536)
        require(hash(upstream) == rs.getString(5) && analysis["modelResult"] == strictJson(upstream))
        val model = CardFiveClassCodec.decode(upstream)
        val comparison = model.policyComparisons.single { it.policyId == policy }
        require(model.featureSnapshot.categorical.none { (name, value) -> name in fields && fields[name] != value } &&
            comparison.alert == analysis["alert"].booleanValue() &&
            model.observedContext.historyRowsSupplied == analysis["historyCount"].longValue())
        SavedRecord(fields, analysis)
    }, id).singleOrNull()

    internal fun execute(command: AnalysisCommand): AnalysisOutcome {
        val binding = mapper.writeValueAsBytes(listOf("fiveclass-analysis-v1", "/api/card/fiveclass-candidate/analyses",
            CardFiveClassCodec.identities, command.policyId, CardCalendarTransaction.fields.map { command.transaction.fields[it] }))
        val token = UUID.randomUUID().toString()
        val id = UUID.randomUUID().toString()
        val owner = tx.execute {
            try {
                jdbc.update("""INSERT INTO card_fiveclass_analysis(id,request_key,owner_token,state,lease_until,binding,binding_sha256)
                    VALUES(?,?,?,'RESERVED',DATEADD('SECOND',30,CURRENT_TIMESTAMP),?,?)""", id,command.key,token,binding,hash(binding))
                true
            } catch (_: DuplicateKeyException) { false }
        } == true
        if (!owner) {
            val existing = row(command.key) ?: return AnalysisOutcome.Unavailable
            if (!existing.binding.contentEquals(binding)) return AnalysisOutcome.Conflict
            if (existing.state == "COMPLETED") return AnalysisOutcome.Complete(existing.response!!.copyOf())
            val takeover = jdbc.update("""UPDATE card_fiveclass_analysis SET owner_token=?,state='RESERVED',lease_until=DATEADD('SECOND',30,CURRENT_TIMESTAMP)
                WHERE request_key=? AND owner_token=? AND state IN ('RESERVED','PREPARED') AND lease_until<CURRENT_TIMESTAMP""",token,command.key,existing.token)
            if (takeover != 1) return AnalysisOutcome.Unavailable
        }
        val current = row(command.key) ?: return AnalysisOutcome.Unavailable
        fun release() { jdbc.update("DELETE FROM card_fiveclass_analysis WHERE request_key=? AND owner_token=? AND state IN ('RESERVED','PREPARED')", command.key,token) }
        val snapshot = try { reference.snapshot(command.transaction,40000) } catch (_: IllegalStateException) { release(); return AnalysisOutcome.Unavailable }
        if (snapshot.events.size > 40000) { release(); return AnalysisOutcome.TooLarge }
        val request = try { CardFiveClassRequest.create(command.transaction.fields,snapshot.events.map { it.fields },snapshot.months) }
            catch (_: IllegalArgumentException) { release(); return AnalysisOutcome.Unavailable }
        val outgoing = try { encodeFiveClassRequest(request) } catch (_: CardFiveClassException) { release(); return AnalysisOutcome.TooLarge }
        val prepared = jdbc.update("""UPDATE card_fiveclass_analysis SET state='PREPARED', dataset_id=?,months=?,event_ids=?,model_request=?,model_request_sha256=?
            WHERE request_key=? AND owner_token=? AND state='RESERVED'""",snapshot.datasetId,mapper.writeValueAsString(snapshot.months),
            mapper.writeValueAsString(snapshot.events.map { it.id }),outgoing,hash(outgoing),command.key,token)
        if (prepared != 1) return AnalysisOutcome.Unavailable
        val dispatched = jdbc.update("UPDATE card_fiveclass_analysis SET state='DISPATCHED' WHERE request_key=? AND owner_token=? AND state='PREPARED'",command.key,token)
        if (dispatched != 1) return AnalysisOutcome.Unavailable
        val evidence = try { client.scorePrepared(outgoing) } catch (e: CardFiveClassException) {
            jdbc.update("UPDATE card_fiveclass_analysis SET state='UNCERTAIN' WHERE request_key=? AND owner_token=? AND state='DISPATCHED'",command.key,token)
            return if (e.category in setOf(CardFiveClassException.Category.INVALID_RESPONSE,CardFiveClassException.Category.MEDIA_TYPE,
                    CardFiveClassException.Category.RESPONSE_TOO_LARGE,CardFiveClassException.Category.HTTP_STATUS)) AnalysisOutcome.BadUpstream else AnalysisOutcome.Unavailable
        }
        val result = evidence.result
        val expected = command.transaction.fields
        val context = result.observedContext
        if (result.featureSnapshot.categorical.any { (name,value) -> name in expected && expected[name] != value } ||
            context.historyRowsSupplied != snapshot.events.size.toLong() || context.relevantHistoryRowsUsed != snapshot.events.size.toLong() ||
            context.cardPastTransactionCount != snapshot.events.count { it.fields["카드KEY"] == command.transaction.card }.toLong() ||
            context.merchantPastTransactionCount != snapshot.events.count { it.fields["가맹점KEY"] == command.transaction.merchant }.toLong()) {
            jdbc.update("UPDATE card_fiveclass_analysis SET state='UNCERTAIN' WHERE request_key=? AND owner_token=? AND state='DISPATCHED'",command.key,token)
            return AnalysisOutcome.BadUpstream
        }
        val selected = result.policyComparisons.single { it.policyId == command.policyId }
        val raw = evidence.bytes()
        val prefix = mapper.writeValueAsBytes(mapOf("id" to current.id,"policyId" to selected.policyId,"alert" to selected.alert,
            "referenceDatasetId" to snapshot.datasetId,"historyCount" to snapshot.events.size))
        val response = prefix.copyOf(prefix.size-1) + ",\"modelResult\":".toByteArray() + raw + "}".toByteArray()
        val completed = jdbc.update("""UPDATE card_fiveclass_analysis SET state='COMPLETED',upstream=?,upstream_sha256=?,status=201,content_type='application/json',response=?
            WHERE request_key=? AND owner_token=? AND state IN ('DISPATCHED','UNCERTAIN')""",raw,hash(raw),response,command.key,token)
        return if (completed == 1) AnalysisOutcome.Complete(response.copyOf()) else AnalysisOutcome.Unavailable
    }
    @PreDestroy fun close() = client.close()
}
