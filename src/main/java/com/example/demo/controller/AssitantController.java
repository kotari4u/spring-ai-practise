package com.example.demo.controller;

import jakarta.annotation.PostConstruct;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.vectorstore.QuestionAnswerAdvisor;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.chat.prompt.PromptTemplate;
import org.springframework.ai.document.Document;
import org.springframework.ai.document.MetadataMode;
import org.springframework.ai.openai.OpenAiEmbeddingModel;
import org.springframework.ai.openai.OpenAiEmbeddingOptions;
import org.springframework.ai.openai.api.OpenAiApi;
import org.springframework.ai.reader.tika.TikaDocumentReader;
import org.springframework.ai.retry.RetryUtils;
import org.springframework.ai.transformer.splitter.TokenTextSplitter;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.SimpleVectorStore;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.Resource;
import org.springframework.core.io.ResourceLoader;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;


@RestController
@RequestMapping("/ai")
public class AssitantController {
	Logger log = LoggerFactory.getLogger(AssitantController.class);
	private ChatClient aiClient;
	private SimpleVectorStore simpleVectorStore;
	
	@Value("${spring.ai.openai.api-key}")
	private String openApiKey;
	
	@Autowired
	ChatClient.Builder aiBuilder;
	
	@Autowired
	private ResourceLoader resourceLoader;
	
	private final PromptTemplate ragPromptTemplate = new PromptTemplate("""
        You are a trading analyst AI assistant. Use the following trade data context to answer the user's question.
        Be specific and provide insights based on the actual trade data provided.
        
        TRADE DATA CONTEXT:
        {context}
        
        USER QUESTION: {question}
        
        Please provide a comprehensive analysis based on the trade data. Include specific details like:
        - Trade volumes and values
        - Price movements
        - Trading patterns
        - Risk analysis
        - Market insights
        
        Answer:
        """);
	@PostConstruct
	public void init() {
		
		
		var openAiApi = OpenAiApi.builder()
				.apiKey(openApiKey)
				.build();
		
		var embeddingModel = new OpenAiEmbeddingModel(
				openAiApi,
				MetadataMode.EMBED,
				OpenAiEmbeddingOptions.builder()
						.model("text-embedding-ada-002")
						.user("user-6")
						.build(),
				RetryUtils.DEFAULT_RETRY_TEMPLATE);
		
		embeddingModel.embed(new Document(""));
		
		this.simpleVectorStore = SimpleVectorStore.builder(embeddingModel).build();
		
		addTextFile(this.resourceLoader.getResource("classpath:TradeData.txt"));
		
		this.aiClient = aiBuilder
				.defaultAdvisors(new QuestionAnswerAdvisor(simpleVectorStore))
				.build();
	}
	
	@GetMapping("/{user}")
	public String inquire(@PathVariable String user, @RequestParam(name="query") String query){
		SearchRequest searchRequest = SearchRequest.builder().query(query).build();
		
		String context = this.simpleVectorStore.similaritySearch(searchRequest).stream()
				.map(doc -> doc.getFormattedContent())
				.collect(Collectors.joining("\n\n"));
		
		// Create prompt with context
		Map<String, Object> promptVariables = Map.of(
				"context", context,
				"question", query
		);
		
		Prompt prompt = ragPromptTemplate.create(promptVariables);
		return this.aiClient.prompt(prompt).call().content();
	}
	
	// Method 2: Add text file using Tika reader (supports multiple formats)
	private void addTextFile(Resource textResource) {
		TikaDocumentReader tikaReader = new TikaDocumentReader(textResource);
		List<Document> documents = tikaReader.get();
		
		// Split documents
		TokenTextSplitter splitter = new TokenTextSplitter(512, 100, 5, 10000, true);
		List<Document> splitDocuments = splitter.apply(documents);
		
		// Add metadata
		splitDocuments.forEach(doc -> {
			doc.getMetadata().put("source", textResource.getFilename());
			doc.getMetadata().put("type", "text");
		});
		
		
		log.info("Stored file");
		// Store in vector database
		this.simpleVectorStore.add(splitDocuments);
	}
}
